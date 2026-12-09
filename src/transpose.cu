/*
 * MicroHH
 * Copyright (c) 2011-2024 Chiel van Heerwaarden
 * Copyright (c) 2011-2024 Thijs Heus
 * Copyright (c) 2014-2024 Bart van Stratum
 *
 * This file is part of MicroHH
 *
 * MicroHH is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.

 * MicroHH is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.

 * You should have received a copy of the GNU General Public License
 * along with MicroHH.  If not, see <http://www.gnu.org/licenses/>.
 */

#include <type_traits>
#include <vector>
#include "master.h"
#include "grid.h"
#include "tools.h"
#include "transpose.h"

#ifdef USEMPI
namespace
{
    template<typename TF>
    MPI_Datatype mpi_fp_type() { return std::is_same<TF, double>::value ? MPI_DOUBLE : MPI_FLOAT; }

    // Copy the blocks of a transpose between a field and a buffer, in which the blocks for
    // the processes follow one after another. A block has na x nb x nc values.
    // In the field, value (a, b, c) of block n has the index n*sn + a*sa + b*sb + c*sc.
    template<typename TF> __global__
    void copy_blocks_g(TF* const __restrict__ buffer, TF* const __restrict__ fld,
                       const bool to_buffer,
                       const int na, const int nb, const int nc,
                       const int sn, const int sa, const int sb, const int sc)
    {
        const int a = blockIdx.x*blockDim.x + threadIdx.x;
        const int b = blockIdx.y*blockDim.y + threadIdx.y;
        const int c = blockIdx.z % nc;
        const int n = blockIdx.z / nc;

        if (a < na && b < nb)
        {
            const int ibuffer = a + b*na + c*na*nb + n*na*nb*nc;
            const int ifld    = n*sn + a*sa + b*sb + c*sc;

            if (to_buffer)
                buffer[ibuffer] = fld[ifld];
            else
                fld[ifld] = buffer[ibuffer];
        }
    }

    template<typename TF>
    void copy_blocks(TF* const buffer, TF* const fld, const bool to_buffer, const int np,
                     const int na, const int nb, const int nc,
                     const int sn, const int sa, const int sb, const int sc)
    {
        const int blocki = 64;
        const int blockj = 4;
        const int gridi  = na/blocki + (na%blocki > 0);
        const int gridj  = nb/blockj + (nb%blockj > 0);

        dim3 gridGPU (gridi, gridj, nc*np);
        dim3 blockGPU(blocki, blockj, 1);

        copy_blocks_g<TF><<<gridGPU, blockGPU>>>(
            buffer, fld, to_buffer, na, nb, nc, sn, sa, sb, sc);
        cuda_check_error();
    }

    // Send block n of as to process n of the communicator, and receive its block into block n of ar.
    template<typename TF>
    void exchange_blocks(Master& master, TF* const ar, TF* const as,
                         const int nblock, const int np, const int id, MPI_Comm comm)
    {
        #ifdef USEGPUAWAREMPI
        // MPI reads the device memory, wait until the kernels have filled it.
        cuda_safe_call(cudaDeviceSynchronize());
        TF* const ar_mpi = ar;
        TF* const as_mpi = as;
        #else
        // MPI cannot handle device memory, exchange the blocks through the memory of the host.
        // The buffers are kept between the calls.
        static std::vector<TF> ar_h;
        static std::vector<TF> as_h;
        if (ar_h.size() < np*nblock)
        {
            ar_h.resize(np*nblock);
            as_h.resize(np*nblock);
        }
        cuda_safe_call(cudaMemcpy(as_h.data(), as, np*nblock*sizeof(TF), cudaMemcpyDeviceToHost));
        TF* const ar_mpi = ar_h.data();
        TF* const as_mpi = as_h.data();
        #endif

        for (int n=0; n<np; ++n)
        {
            if (n == id)
                continue;

            MPI_Isend(&as_mpi[n*nblock], nblock, mpi_fp_type<TF>(), n, 1, comm, master.get_request_ptr());
            MPI_Irecv(&ar_mpi[n*nblock], nblock, mpi_fp_type<TF>(), n, 1, comm, master.get_request_ptr());
        }

        master.wait_all();

        #ifndef USEGPUAWAREMPI
        cuda_safe_call(cudaMemcpy(ar, ar_h.data(), np*nblock*sizeof(TF), cudaMemcpyHostToDevice));
        #endif

        // The block of the process itself is copied on the device.
        cuda_safe_call(cudaMemcpy(&ar[id*nblock], &as[id*nblock], nblock*sizeof(TF), cudaMemcpyDeviceToDevice));
    }
}

// The fields have no ghost cells and the following orientations on the GPU:
// z:  i + j*imax   + k*imax*jmax,     with imax   x jmax   x ktot   values
// x:  i + j*itot   + k*itot*jmax,     with itot   x jmax   x kblock values
// y:  j + i*jtot   + k*jtot*iblock,   with jtot   x iblock x kblock values
// z after the transforms:
//     i + j*iblock + k*iblock*jblock, with iblock x jblock x ktot   values
// The blocks that are exchanged are those of Transpose::exec_zx() etc. on the CPU.

template<typename TF>
void Transpose<TF>::exec_zx_g(TF* const ar, TF* const as, TF* const tmp)
{
    auto& gd = grid.get_grid_data();
    auto& md = master.get_MPI_data();

    // The blocks are the slabs of the z-orientation, which are sent as they are.
    exchange_blocks(master, tmp, as, gd.imax*gd.jmax*gd.kblock, md.npx, md.mpicoordx, md.commx);

    copy_blocks(tmp, ar, false, md.npx, gd.imax, gd.jmax, gd.kblock,
                gd.imax, 1, gd.itot, gd.itot*gd.jmax);
}

template<typename TF>
void Transpose<TF>::exec_xz_g(TF* const ar, TF* const as, TF* const tmp)
{
    auto& gd = grid.get_grid_data();
    auto& md = master.get_MPI_data();

    copy_blocks(tmp, as, true, md.npx, gd.imax, gd.jmax, gd.kblock,
                gd.imax, 1, gd.itot, gd.itot*gd.jmax);

    exchange_blocks(master, ar, tmp, gd.imax*gd.jmax*gd.kblock, md.npx, md.mpicoordx, md.commx);
}

template<typename TF>
void Transpose<TF>::exec_xy_g(TF* const ar, TF* const as, TF* const tmp)
{
    auto& gd = grid.get_grid_data();
    auto& md = master.get_MPI_data();

    copy_blocks(tmp, as, true, md.npy, gd.iblock, gd.jmax, gd.kblock,
                gd.iblock, 1, gd.itot, gd.itot*gd.jmax);

    // The sent field is not needed anymore and receives the blocks.
    exchange_blocks(master, as, tmp, gd.iblock*gd.jmax*gd.kblock, md.npy, md.mpicoordy, md.commy);

    copy_blocks(as, ar, false, md.npy, gd.iblock, gd.jmax, gd.kblock,
                gd.jmax, gd.jtot, 1, gd.jtot*gd.iblock);
}

template<typename TF>
void Transpose<TF>::exec_yx_g(TF* const ar, TF* const as, TF* const tmp)
{
    auto& gd = grid.get_grid_data();
    auto& md = master.get_MPI_data();

    copy_blocks(tmp, as, true, md.npy, gd.iblock, gd.jmax, gd.kblock,
                gd.jmax, gd.jtot, 1, gd.jtot*gd.iblock);

    // The sent field is not needed anymore and receives the blocks.
    exchange_blocks(master, as, tmp, gd.iblock*gd.jmax*gd.kblock, md.npy, md.mpicoordy, md.commy);

    copy_blocks(as, ar, false, md.npy, gd.iblock, gd.jmax, gd.kblock,
                gd.iblock, 1, gd.itot, gd.itot*gd.jmax);
}

template<typename TF>
void Transpose<TF>::exec_yz_g(TF* const ar, TF* const as, TF* const tmp)
{
    auto& gd = grid.get_grid_data();
    auto& md = master.get_MPI_data();

    copy_blocks(tmp, as, true, md.npx, gd.iblock, gd.jblock, gd.kblock,
                gd.jblock, gd.jtot, 1, gd.jtot*gd.iblock);

    // The blocks are the slabs of the z-orientation, which are received in their place.
    exchange_blocks(master, ar, tmp, gd.iblock*gd.jblock*gd.kblock, md.npx, md.mpicoordx, md.commx);
}

template<typename TF>
void Transpose<TF>::exec_zy_g(TF* const ar, TF* const as, TF* const tmp)
{
    auto& gd = grid.get_grid_data();
    auto& md = master.get_MPI_data();

    exchange_blocks(master, tmp, as, gd.iblock*gd.jblock*gd.kblock, md.npx, md.mpicoordx, md.commx);

    copy_blocks(tmp, ar, false, md.npx, gd.iblock, gd.jblock, gd.kblock,
                gd.jblock, gd.jtot, 1, gd.jtot*gd.iblock);
}
#endif


#ifdef FLOAT_SINGLE
template class Transpose<float>;
#else
template class Transpose<double>;
#endif

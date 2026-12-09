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
#include "master.h"
#include "grid.h"
#include "tools.h"
#include "boundary_cyclic.h"

namespace
{
    template<typename TF> __global__
    void boundary_cyclic_x_g(TF* const __restrict__ data,
                             const int icells, const int jcells, const int kcells,
                             const int istart, const int jstart,
                             const int iend,   const int jend,
                             const int igc,    const int jgc)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        const int j = blockIdx.y*blockDim.y + threadIdx.y;
        const int k = blockIdx.z;

        const int jj = icells;
        const int kk = icells*jcells;

        // East-west
        if (k < kcells && j < jcells && i < igc)
        {
            const int ijk0 = i          + j*jj + k*kk;
            const int ijk1 = iend-igc+i + j*jj + k*kk;
            const int ijk2 = i+iend     + j*jj + k*kk;
            const int ijk3 = i+istart   + j*jj + k*kk;

            data[ijk0] = data[ijk1];
            data[ijk2] = data[ijk3];
        }
    }

    template<typename TF> __global__
    void boundary_cyclic_y_g(TF* const __restrict__ data,
                             const int icells, const int jcells, const int kcells,
                             const int istart, const int jstart,
                             const int iend,   const int jend,
                             const int igc,    const int jgc)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        const int j = blockIdx.y*blockDim.y + threadIdx.y;
        const int k = blockIdx.z;

        const int jj = icells;
        const int kk = icells*jcells;

        // North-south
        if (jend-jstart == 1)
        {
            if (k < kcells && j < jgc && i < icells)
            {
                const int ijkref   = i + jstart*jj   + k*kk;
                const int ijknorth = i + j*jj        + k*kk;
                const int ijksouth = i + (jend+j)*jj + k*kk;
                data[ijknorth] = data[ijkref];
                data[ijksouth] = data[ijkref];
            }
        }
        else
        {
            if (k < kcells && j < jgc && i < icells)
            {
                const int ijk0 = i + j           *jj + k*kk;
                const int ijk1 = i + (jend-jgc+j)*jj + k*kk;
                const int ijk2 = i + (j+jend  )  *jj + k*kk;
                const int ijk3 = i + (j+jstart)  *jj + k*kk;

                data[ijk0] = data[ijk1];
                data[ijk2] = data[ijk3];
            }
        }
    }

    #ifdef USEMPI
    template<typename TF>
    MPI_Datatype mpi_fp_type() { return std::is_same<TF, double>::value ? MPI_DOUBLE : MPI_FLOAT; }

    // Copy the two edges that are sent to the neighbours into the first half of the buffer.
    // An edge spans ni x nj x nk grid cells, out1 and out2 are the indices of its first cell.
    template<typename TF> __global__
    void pack_edges_g(TF* const __restrict__ edge, const TF* const __restrict__ data,
                      const int out1, const int out2,
                      const int ni, const int nj, const int nk,
                      const int icells, const int ijcells)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        const int j = blockIdx.y*blockDim.y + threadIdx.y;
        const int k = blockIdx.z;

        if (i < ni && j < nj && k < nk)
        {
            const int nedge = ni*nj*nk;
            const int n     = i + j*ni + k*ni*nj;
            const int ijk   = i + j*icells + k*ijcells;

            edge[n        ] = data[out1 + ijk];
            edge[n + nedge] = data[out2 + ijk];
        }
    }

    // Copy the two edges that are received from the neighbours from the second half of the buffer.
    template<typename TF> __global__
    void unpack_edges_g(TF* const __restrict__ data, const TF* const __restrict__ edge,
                        const int in1, const int in2,
                        const int ni, const int nj, const int nk,
                        const int icells, const int ijcells)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        const int j = blockIdx.y*blockDim.y + threadIdx.y;
        const int k = blockIdx.z;

        if (i < ni && j < nj && k < nk)
        {
            const int nedge = ni*nj*nk;
            const int n     = i + j*ni + k*ni*nj;
            const int ijk   = i + j*icells + k*ijcells;

            data[in1 + ijk] = edge[n + 2*nedge];
            data[in2 + ijk] = edge[n + 3*nedge];
        }
    }

    // Exchange two edges with the neighbours n1 and n2, as Boundary_cyclic::exec() does on the CPU.
    template<typename TF>
    void exchange_edges_g(
            Master& master, cuda_vector<TF>& edge_g, TF* const data,
            const int out1, const int in1, const int out2, const int in2,
            const int ni, const int nj, const int nk,
            const int icells, const int ijcells,
            const int n1, const int n2,
            const dim3 gridGPU, const dim3 blockGPU)
    {
        auto& md = master.get_MPI_data();

        const int nedge = ni*nj*nk;
        if (edge_g.size() < 4*nedge)
            edge_g.allocate(4*nedge);

        pack_edges_g<TF><<<gridGPU, blockGPU>>>(
            edge_g.data(), data, out1, out2, ni, nj, nk, icells, ijcells);

        #ifdef USEGPUAWAREMPI
        // MPI reads the device memory, wait until the kernel has filled the buffer.
        cuda_safe_call(cudaDeviceSynchronize());
        TF* const edge = edge_g.data();
        #else
        // MPI cannot handle device memory, exchange the edges through the memory of the host.
        // The buffer is kept between the calls.
        static std::vector<TF> edge_h;
        if (edge_h.size() < 4*nedge)
            edge_h.resize(4*nedge);
        cuda_safe_call(cudaMemcpy(edge_h.data(), edge_g.data(), 2*nedge*sizeof(TF), cudaMemcpyDeviceToHost));
        TF* const edge = edge_h.data();
        #endif

        MPI_Isend(&edge[0      ], nedge, mpi_fp_type<TF>(), n1, 1, md.commxy, master.get_request_ptr());
        MPI_Irecv(&edge[2*nedge], nedge, mpi_fp_type<TF>(), n2, 1, md.commxy, master.get_request_ptr());
        MPI_Isend(&edge[nedge  ], nedge, mpi_fp_type<TF>(), n2, 2, md.commxy, master.get_request_ptr());
        MPI_Irecv(&edge[3*nedge], nedge, mpi_fp_type<TF>(), n1, 2, md.commxy, master.get_request_ptr());
        master.wait_all();

        #ifndef USEGPUAWAREMPI
        cuda_safe_call(cudaMemcpy(edge_g.data() + 2*nedge, &edge[2*nedge], 2*nedge*sizeof(TF), cudaMemcpyHostToDevice));
        #endif

        unpack_edges_g<TF><<<gridGPU, blockGPU>>>(
            data, edge_g.data(), in1, in2, ni, nj, nk, icells, ijcells);
    }
    #endif
}

template<typename TF>
void Boundary_cyclic<TF>::exec_g(TF* data)
{
    auto& gd = grid.get_grid_data();

    const int blocki_x = gd.igc;
    const int blockj_x = 256 / gd.igc + (256%gd.igc > 0);
    const int gridi_x  = 1;
    const int gridj_x  = gd.jcells/blockj_x + (gd.jcells%blockj_x > 0);

    const int blocki_y = 256 / gd.jgc + (256%gd.jgc > 0);
    const int blockj_y = gd.jgc;
    const int gridi_y  = gd.icells/blocki_y + (gd.icells%blocki_y > 0);
    const int gridj_y  = 1;

    dim3 gridGPUx (gridi_x,  gridj_x,  gd.kcells);
    dim3 blockGPUx(blocki_x, blockj_x, 1);

    dim3 gridGPUy (gridi_y,  gridj_y,  gd.kcells);
    dim3 blockGPUy(blocki_y, blockj_y, 1);

    // With more than one process in a direction, the edges are exchanged with the neighbours.
    // The east-west edges are exchanged first, to have the correct values in the corners.
    #ifdef USEMPI
    auto& md = master.get_MPI_data();

    if (md.npx > 1)
        exchange_edges_g(
            master, edge_g, data,
            gd.iend-gd.igc, 0, gd.istart, gd.iend,
            gd.igc, gd.jcells, gd.kcells, gd.icells, gd.ijcells,
            md.neast, md.nwest, gridGPUx, blockGPUx);
    else
    #endif
    boundary_cyclic_x_g<TF><<<gridGPUx,blockGPUx>>>(
        data, gd.icells, gd.jcells, gd.kcells,
        gd.istart, gd.jstart, gd.iend, gd.jend, gd.igc, gd.jgc);

    #ifdef USEMPI
    if (md.npy > 1)
        exchange_edges_g(
            master, edge_g, data,
            (gd.jend-gd.jgc)*gd.icells, 0, gd.jstart*gd.icells, gd.jend*gd.icells,
            gd.icells, gd.jgc, gd.kcells, gd.icells, gd.ijcells,
            md.nnorth, md.nsouth, gridGPUy, blockGPUy);
    else
    #endif
    boundary_cyclic_y_g<TF><<<gridGPUy,blockGPUy>>>(
        data, gd.icells, gd.jcells, gd.kcells,
        gd.istart, gd.jstart, gd.iend, gd.jend, gd.igc, gd.jgc);

    cuda_check_error();
}

template<typename TF>
void Boundary_cyclic<TF>::exec_2d_g(TF* data)
{
    auto& gd = grid.get_grid_data();

    const int blocki_x = gd.igc;
    const int blockj_x = 256 / gd.igc + (256%gd.igc > 0);
    const int gridi_x  = 1;
    const int gridj_x  = gd.jcells/blockj_x + (gd.jcells%blockj_x > 0);

    const int blocki_y = 256 / gd.jgc + (256%gd.jgc > 0);
    const int blockj_y = gd.jgc;
    const int gridi_y  = gd.icells/blocki_y + (gd.icells%blocki_y > 0);
    const int gridj_y  = 1;

    dim3 gridGPUx (gridi_x,  gridj_x,  1);
    dim3 blockGPUx(blocki_x, blockj_x, 1);

    dim3 gridGPUy (gridi_y,  gridj_y,  1);
    dim3 blockGPUy(blocki_y, blockj_y, 1);

    #ifdef USEMPI
    auto& md = master.get_MPI_data();

    if (md.npx > 1)
        exchange_edges_g(
            master, edge_g, data,
            gd.iend-gd.igc, 0, gd.istart, gd.iend,
            gd.igc, gd.jcells, 1, gd.icells, gd.ijcells,
            md.neast, md.nwest, gridGPUx, blockGPUx);
    else
    #endif
    boundary_cyclic_x_g<TF><<<gridGPUx,blockGPUx>>>(
        data, gd.icells, gd.jcells, gd.kcells,
        gd.istart, gd.jstart, gd.iend, gd.jend, gd.igc, gd.jgc);

    #ifdef USEMPI
    if (md.npy > 1)
        exchange_edges_g(
            master, edge_g, data,
            (gd.jend-gd.jgc)*gd.icells, 0, gd.jstart*gd.icells, gd.jend*gd.icells,
            gd.icells, gd.jgc, 1, gd.icells, gd.ijcells,
            md.nnorth, md.nsouth, gridGPUy, blockGPUy);
    else
    #endif
    boundary_cyclic_y_g<TF><<<gridGPUy,blockGPUy>>>(
        data, gd.icells, gd.jcells, gd.kcells,
        gd.istart, gd.jstart, gd.iend, gd.jend, gd.igc, gd.jgc);

    cuda_check_error();
}


#ifdef FLOAT_SINGLE
template class Boundary_cyclic<float>;
#else
template class Boundary_cyclic<double>;
#endif

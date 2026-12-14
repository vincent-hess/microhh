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

#ifndef MASTER_H
#define MASTER_H

#ifdef USEMPI
#include <mpi.h>
#endif
#include <string>
#include "input.h"

class Input;

struct MPI_data
{
    int nprocs;
    int npx;
    int npy;
    int mpiid;
    int mpicoordx;
    int mpicoordy;

    #ifdef USEMPI
    int nnorth;
    int nsouth;
    int neast;
    int nwest;

    MPI_Comm commxy;
    MPI_Comm commx;
    MPI_Comm commy;
    #endif
};

class Master
{
    public:
        Master();
        ~Master();

        void start();
        void init(Input&);

        double get_wall_clock_time();
        bool at_wall_clock_limit();

        // Overload the broadcast function.
        void broadcast(char*, int, int mpiid_to_send=0);
        void broadcast(signed char*, int, int mpiid_to_send=0);
        void broadcast(int*, int, int mpiid_to_send=0);
        void broadcast(bool*, int, int mpiid_to_send=0);
        void broadcast(double*, int, int mpiid_to_send=0);
        void broadcast(float*, int, int mpiid_to_send=0);
        void broadcast(unsigned long*, int, int mpiid_to_send=0);

        // Overload the sum function.
        void sum(int*, int);
        void sum(double*, int);
        void sum(float*, int);

        // Overload the max function.
        void max(double*, int);
        void max(float*, int);

        // Overload the min function.
        void min(double*, int);
        void min(float*, int);

        void print_message(const char *format, ...);
        void print_message(const std::ostringstream&);
        void print_message(const std::string&);

        void print_warning(const char *format, ...);
        void print_warning(const std::ostringstream&);
        void print_warning(const std::string&);

        int get_mpiid() const { return md.mpiid; }
        int calc_mpiid(const int, const int);
        #ifdef USEOUTPUTTHREAD
        // In GPU runs with MPI the output can run in a task beside the time loop. Inside the
        // task the MPI calls use copies of the communicators and their own requests.
        const MPI_data& get_MPI_data() const { return in_output_task ? md_out : md; }
        bool get_sw_output_thread() const { return sw_output_thread; }
        void set_in_output_task(const bool);
        #else
        const MPI_data& get_MPI_data() const { return md; }
        #endif

        #ifdef USEMPI
        MPI_Request* get_request_ptr();
        void wait_all();
        #endif

    private:
        bool initialized;
        bool allocated;

        double wall_clock_start;
        double wall_clock_end;

        MPI_data md;

        #ifdef USEMPI
        MPI_Request* reqs;
        int reqsn;

        #ifdef USEOUTPUTTHREAD
        // Communicators and requests of the output task.
        MPI_data md_out;
        MPI_Request* reqs_out;
        int reqsn_out;

        bool mpi_thread_multiple;
        bool sw_output_thread;
        int gpu_device;
        static thread_local bool in_output_task;
        #endif

        int check_error(int);
        #endif
};
#endif

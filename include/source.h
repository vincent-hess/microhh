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

#ifndef SOURCE_H
#define SOURCE_H

#include <map>
#include <memory>
#include <string>
#include <vector>

class Master;
class Input;
class Netcdf_handle;
template<typename> class Grid;
template<typename> class Fields;
template<typename> class Timeloop;
template<typename> class Thermo;
template<typename> class Dump;
template<typename> class Cross;


template<typename TF>
class Source
{
    public:
        Source(Master&, Grid<TF>&, Fields<TF>&, Input&);
        virtual ~Source();

        static std::shared_ptr<Source> factory(Master&, Grid<TF>&, Fields<TF>&, Input&);

        virtual void init() = 0;
        virtual void create(Input&, Timeloop<TF>&, Netcdf_handle&) = 0;
        virtual void exec(Thermo<TF>&, Timeloop<TF>&) = 0;
        virtual void update_time_dependent(Timeloop<TF>&) = 0;

        void exec_age(); ///< Let the age tracers grow by the emitted tracers that they follow.

        void create_output(Dump<TF>&, Cross<TF>&);   ///< Take the ages requested in the dumps and cross-sections.
        void exec_dump(Dump<TF>&, unsigned long);    ///< Write the requested ages as 3D fields.
        void exec_cross(Cross<TF>&, unsigned long);  ///< Write the requested ages as cross-sections.

        #ifdef USECUDA
        virtual void prepare_device() = 0;
        #endif

    protected:
        Master& master; ///< Pointer to master class.
        Grid<TF>& grid; ///< Pointer to grid class.
        Fields<TF>& fields; ///< Pointer to fields class.

        bool sw_age; ///< Switch for the age tracers.
        std::map<std::string, std::vector<std::string>> age_map; ///< Age tracer and the emitted tracers that it follows.

        TF age_threshold; ///< No age where the tracer is below this fraction of its maximum in the domain.
        std::vector<std::string> age_dumplist;  ///< Ages written as 3D fields.
        std::vector<std::string> age_crosslist; ///< Ages written as cross-sections.

        void calc_age(TF*, const std::string&); ///< Age [s] of entry `<name>` of `agelist`.
};
#endif

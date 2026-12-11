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

#include "grid.h"
#include "fields.h"
#include "defines.h"
#include "master.h"
#include "field3d_operators.h"

#include "source.h"
#include "source_disabled.h"
#include "source_gaussian.h"
#include "source_3d.h"

#ifndef USECUDA
namespace
{
    template<typename TF>
    void add_age_tend(
            TF* const restrict tend, const TF* const restrict tracer,
            const int istart, const int iend, const int jstart, const int jend, const int kstart, const int kend,
            const int jj, const int kk)
    {
        for (int k=kstart; k<kend; ++k)
            for (int j=jstart; j<jend; ++j)
                #pragma ivdep
                for (int i=istart; i<iend; ++i)
                {
                    const int ijk = i + j*jj + k*kk;
                    tend[ijk] += tracer[ijk];
                }
    }
}
#endif

template<typename TF>
Source<TF>::Source(Master& masterin, Grid<TF>& gridin, Fields<TF>& fieldsin, Input& input) :
    master(masterin), grid(gridin), fields(fieldsin)
{
    // Age tracers. Every entry of `agelist` gets the prognostic scalar `<entry>_age`, which
    // grows by the emitted tracers of `agetracer[<entry>]` (default: the entry itself) per
    // second. The ratio of the two is the mean time since emission.
    // With `swage_follow` (default) the age tracer takes the diffusivity, the open boundaries,
    // the limiters and the decay of its tracer, the first one if there are several.
    sw_age = input.get_item<bool>("source", "swage", "", false);

    if (sw_age)
    {
        auto& gd = grid.get_grid_data();
        const std::string group_name = "default";

        const bool sw_age_follow = input.get_item<bool>("source", "swage_follow", "", true);
        const std::vector<std::string> agelist = input.get_list<std::string>("source", "agelist", "");

        for (const std::string& name : agelist)
        {
            const std::vector<std::string> tracers = input.get_list<std::string>(
                    "source", "agetracer", name, std::vector<std::string>{name});

            for (const std::string& tracer : tracers)
                if (fields.sp.find(tracer) == fields.sp.end())
                    throw std::runtime_error(
                            "Age tracer \"" + name + "\": \"" + tracer + "\" is not a prognostic scalar.");

            const std::string age_name = name + "_age";
            fields.init_prognostic_field(age_name, "Age concentration of " + name, "s", group_name, gd.sloc, false);

            if (sw_age_follow)
            {
                fields.sp.at(age_name)->visc = fields.sp.at(tracers[0])->visc;
                fields.reference_name[age_name] = tracers[0];
            }
            else
                fields.sp.at(age_name)->visc = input.get_item<TF>("fields", "svisc", age_name);

            age_map[age_name] = tracers;
        }
    }
}

template<typename TF>
Source<TF>::~Source()
{
}

#ifndef USECUDA
template<typename TF>
void Source<TF>::exec_age()
{
    if (!sw_age)
        return;

    auto& gd = grid.get_grid_data();

    for (auto& it : age_map)
        for (const std::string& tracer : it.second)
            add_age_tend<TF>(
                    fields.st.at(it.first)->fld.data(), fields.sp.at(tracer)->fld.data(),
                    gd.istart, gd.iend, gd.jstart, gd.jend, gd.kstart, gd.kend,
                    gd.icells, gd.ijcells);
}
#endif

template<typename TF>
std::shared_ptr<Source<TF>> Source<TF>::factory(
        Master& masterin, Grid<TF>& gridin, Fields<TF>& fieldsin, Input& inputin)
{
    std::string sw_source = inputin.get_item<std::string>("source", "swsource", "", "0");

    if (sw_source == "1")
    {
        masterin.print_warning("swsource=1 is deprecated. Defaulting to swsource=gaussian\n");
        sw_source = "gaussian";
    }

    if (sw_source == "0")
        return std::make_shared<Source_disabled<TF>>(masterin, gridin, fieldsin, inputin);
    else if (sw_source == "gaussian")
        return std::make_shared<Source_gaussian<TF>>(masterin, gridin, fieldsin, inputin);
    else if (sw_source == "3d")
        return std::make_shared<Source_3d<TF>>(masterin, gridin, fieldsin, inputin);
    else
        throw std::runtime_error("Illegal option for \"swsource\".");
}


#ifdef FLOAT_SINGLE
template class Source<float>;
#else
template class Source<double>;
#endif

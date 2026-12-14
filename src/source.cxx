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

#include <algorithm>
#include <cmath>
#include <limits>

#include "grid.h"
#include "fields.h"
#include "dump.h"
#include "cross.h"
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

namespace
{
    // Age = age concentration / tracer, where the tracer is above `threshold`; NaN elsewhere.
    template<typename TF>
    void calc_age_ratio(
            TF* const restrict age, const TF* const restrict age_conc, const TF* const restrict tracer,
            const TF threshold,
            const int istart, const int iend, const int jstart, const int jend, const int kstart, const int kend,
            const int jj, const int kk)
    {
        const TF no_age = std::numeric_limits<TF>::quiet_NaN();

        for (int k=kstart; k<kend; ++k)
            for (int j=jstart; j<jend; ++j)
                #pragma ivdep
                for (int i=istart; i<iend; ++i)
                {
                    const int ijk = i + j*jj + k*kk;
                    age[ijk] = (tracer[ijk] > threshold) ? age_conc[ijk] / tracer[ijk] : no_age;
                }
    }
}

template<typename TF>
Source<TF>::Source(Master& masterin, Grid<TF>& gridin, Fields<TF>& fieldsin, Input& input) :
    master(masterin), grid(gridin), fields(fieldsin)
{
    // Age tracers. Every entry of `agelist` gets the prognostic scalar `<entry>_age_conc`
    // (age concentration), which grows by the emitted tracers of `agetracer[<entry>]`
    // (default: the entry itself) per second. The ratio of the two, the mean time since
    // emission, can be written as `<entry>_age` in the dumps and cross-sections.
    // With `swage_follow` (default) the age tracer takes the diffusivity, the open boundaries,
    // the limiters and the decay of its tracer, the first one if there are several.
    sw_age = input.get_item<bool>("source", "swage", "", false);

    if (sw_age)
    {
        auto& gd = grid.get_grid_data();
        const std::string group_name = "default";

        const bool sw_age_follow = input.get_item<bool>("source", "swage_follow", "", true);
        const std::vector<std::string> agelist = input.get_list<std::string>("source", "agelist", "");
        age_threshold = input.get_item<TF>("source", "agethreshold", "", TF(1.e-6));

        for (const std::string& name : agelist)
        {
            const std::vector<std::string> tracers = input.get_list<std::string>(
                    "source", "agetracer", name, std::vector<std::string>{name});

            for (const std::string& tracer : tracers)
                if (fields.sp.find(tracer) == fields.sp.end())
                    throw std::runtime_error(
                            "Age tracer \"" + name + "\": \"" + tracer + "\" is not a prognostic scalar.");

            // `<entry>_age` is the name of the age in the output.
            if (fields.ap.find(name + "_age") != fields.ap.end())
                throw std::runtime_error(
                        "Age tracer \"" + name + "\": \"" + name + "_age\" is already a prognostic field.");

            const std::string age_name = name + "_age_conc";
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
void Source<TF>::calc_age(TF* const age, const std::string& name)
{
    auto& gd = grid.get_grid_data();
    const std::string age_name = name + "_age_conc";
    const std::vector<std::string>& tracers = age_map.at(age_name);

    // The tracer that the age belongs to: the sum if there are several.
    auto tracer_sum = fields.get_tmp();
    std::fill(tracer_sum->fld.begin(), tracer_sum->fld.end(), TF(0.));
    for (const std::string& tracer : tracers)
    {
        const TF* const c = fields.sp.at(tracer)->fld.data();
        for (int n=0; n<gd.ncells; ++n)
            tracer_sum->fld[n] += c[n];
    }

    TF tracer_max = TF(0.);
    for (int k=gd.kstart; k<gd.kend; ++k)
        for (int j=gd.jstart; j<gd.jend; ++j)
            for (int i=gd.istart; i<gd.iend; ++i)
                tracer_max = std::max(tracer_max, tracer_sum->fld[i + j*gd.icells + k*gd.ijcells]);
    master.max(&tracer_max, 1);

    std::fill(age, age + gd.ncells, std::numeric_limits<TF>::quiet_NaN());
    calc_age_ratio<TF>(
            age, fields.sp.at(age_name)->fld.data(), tracer_sum->fld.data(),
            age_threshold * tracer_max,
            gd.istart, gd.iend, gd.jstart, gd.jend, gd.kstart, gd.kend,
            gd.icells, gd.ijcells);

    fields.release_tmp(tracer_sum);
}

template<typename TF>
void Source<TF>::create_output(Dump<TF>& dump, Cross<TF>& cross)
{
    if (!sw_age)
        return;

    // The names of the ages that can be written.
    std::vector<std::string> age_names;
    for (auto& it : age_map)
        age_names.push_back(it.first.substr(0, it.first.size() - std::string("_conc").size()));

    if (dump.get_switch())
    {
        std::vector<std::string>& dumplist_global = dump.get_dumplist();
        auto it = dumplist_global.begin();
        while (it != dumplist_global.end())
        {
            if (std::find(age_names.begin(), age_names.end(), *it) != age_names.end())
            {
                age_dumplist.push_back(*it);
                it = dumplist_global.erase(it);
            }
            else
                ++it;
        }
    }

    if (cross.get_switch())
        age_crosslist = cross.get_enabled_variables(age_names);
}

template<typename TF>
void Source<TF>::exec_dump(Dump<TF>& dump, unsigned long iotime)
{
    if (age_dumplist.empty())
        return;

    auto age = fields.get_tmp();
    for (const std::string& name : age_dumplist)
    {
        // `name` is `<entry>_age`.
        calc_age(age->fld.data(), name.substr(0, name.size() - std::string("_age").size()));
        dump.save_dump(age->fld.data(), name, iotime);
    }
    fields.release_tmp(age);
}

template<typename TF>
void Source<TF>::exec_cross(Cross<TF>& cross, unsigned long iotime)
{
    if (age_crosslist.empty())
        return;

    auto& gd = grid.get_grid_data();
    const TF no_offset = TF(0.);

    auto age = fields.get_tmp();
    for (const std::string& name : age_crosslist)
    {
        calc_age(age->fld.data(), name.substr(0, name.size() - std::string("_age").size()));
        cross.cross_simple(age->fld.data(), no_offset, name, iotime, gd.sloc);
    }
    fields.release_tmp(age);
}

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

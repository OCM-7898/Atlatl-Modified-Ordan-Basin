import scenario
from pathlib import Path


PACKAGED_SCENARIO_DIR = Path(__file__).resolve().parent.parent / "scenarios"


def packaged_scenario_factory(filename, **_generator_options):
    """Load a repository-packaged scenario through a stable launcher alias."""
    return scenario.from_file_factory(PACKAGED_SCENARIO_DIR / filename)


scenario_generator_registry = {
    "lydian-republic" : (
        packaged_scenario_factory,
        {'filename': "Lydian_Republic/game/defense_of_the_lydian_republic.scn"},
    ),
    "ordan-basin" : (
        packaged_scenario_factory,
        {'filename': "Ordan_Basin/game/race_for_the_ordan_basin.scn"},
    ),
    # Experiment variant: identical to ordan-basin except maxPhases 72 (36 turns per side, published: 36 / 18).
    "ordan-basin-72p" : (
        packaged_scenario_factory,
        {'filename': "Ordan_Basin/game/race_for_the_ordan_basin_72p.scn"},
    ),
    "clear-inf-6" : (scenario.clear_square_factory, {'size':6, 'min_units':2, 'max_units':4}),
    "clear-inf-5" : (scenario.clear_square_factory, {'size':5, 'min_units':2, 'max_units':4}),
    "city-inf-5" : (scenario.clear_square_factory, {'size':5, 'min_units':2, 'max_units':4, 'num_cities':1}),
    "city-inf-5-fog" : (scenario.clear_square_factory, {'size':5, 'min_units':2, 'max_units':4, 'num_cities':1, "fog_of_war":True}),
    "city-inf-5-bal" : (scenario.clear_square_factory, {'size':5, 'min_units':2, 'max_units':4, 'num_cities':1, 'balance':True}),
    "fog-inf-5" : (scenario.clear_square_factory, {'size':5, 'min_units':1, 'max_units':4, 'num_cities':0, 'max_phases':10, 'fog_of_war':True}),
    "fog-inf-7" : (scenario.clear_square_factory, {'size':7, 'min_units':1, 'max_units':4, 'num_cities':0, 'max_phases':15, 'fog_of_war':True}),
    "city-inf-10" : (scenario.clear_square_factory, {'size':10, 'min_units':5, 'max_units':10, 'num_cities':3}),
    "city-inf-25" : (scenario.clear_square_factory, {'size':25, 'min_units':50, 'max_units':50, 'num_cities':5, 'max_phases':40}),
    "hierarchy-inf-10" : (scenario.hierarchy_factory, {'size':10, 'min_parents':2, 'max_parents':4, 'hierarchy_depth':3, 'hierarchy_branching':3, 'num_cities':0, 'balance':False, 'max_phases':40, 'fog_of_war':False}),
    "hierarchy-inf-30" : (scenario.hierarchy_factory, {'size':30, 'min_parents':1, 'max_parents':3, 'hierarchy_depth':4, 'hierarchy_branching':4, 'num_cities':3, 'balance':False, 'max_phases':40, 'fog_of_war':False}),
    "hierarchy-inf-10-d2-b3" : (scenario.hierarchy_factory, {'size':10, 'min_parents':2, 'max_parents':4, 'hierarchy_depth':2, 'hierarchy_branching':3, 'num_cities':3, 'balance':False, 'max_phases':40, 'fog_of_war':False}),
    "invasion" : (scenario.invasion_factory, {"n_blue":8, "fog_of_war":False, "city_score":24}),
    "invasion-fog" : (scenario.invasion_factory, {"n_blue":8, "fog_of_war":True, "city_score":24}),
    "city-fog-5" : (scenario.clear_square_factory, {'size':5, 'min_units':2, 'max_units':4, 'num_cities':4, 'max_phases':10, 'fog_of_war':True}),
    "hierarchy-inf-20-d2-b4" : (scenario.hierarchy_factory, {'size':20, 'min_parents':1, 'max_parents':2, 'hierarchy_depth':3, 'hierarchy_branching':4, 'num_cities':3, 'balance':False, 'max_phases':40, 'fog_of_war':False}),
}

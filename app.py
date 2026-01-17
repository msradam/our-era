"""
Emergency Routing Assistant - Streamlit Frontend

This is a presentation-only layer. All logic lives in core/engine.py.
"""

import os
from datetime import datetime
import streamlit as st
import folium
from streamlit_folium import st_folium
import json
import requests

from core.engine import (
    RoutingEngine,
    execute_tool,
    BROWNSVILLE_CENTER,
    get_poi_marker_style,
    POI_MARKER_STYLES,
)

# =============================================================================
# Page Config
# =============================================================================

st.set_page_config(
    page_title="Emergency Routing Assistant",
    page_icon="🚨",
    layout="wide"
)

# =============================================================================
# Session State
# =============================================================================

if "messages" not in st.session_state:
    st.session_state.messages = []
if "map_data" not in st.session_state:
    st.session_state.map_data = None
if "engine" not in st.session_state:
    st.session_state.engine = RoutingEngine()

# =============================================================================
# LLM Config
# =============================================================================

OLLAMA_URL = "http://localhost:11434/api/chat"

# Available models for selection
AVAILABLE_MODELS = {
    "Qwen 2.5 3B (Fast)": "qwen2.5:3b",
    "Llama xLAM 8B (Accurate)": "hf.co/Salesforce/Llama-xLAM-2-8b-fc-r-gguf",
}
DEFAULT_MODEL = "Qwen 2.5 3B (Fast)"

# Initialize model selection in session state
if "selected_model" not in st.session_state:
    st.session_state.selected_model = DEFAULT_MODEL

def get_current_model() -> str:
    """Get the currently selected model ID."""
    return AVAILABLE_MODELS.get(st.session_state.selected_model, AVAILABLE_MODELS[DEFAULT_MODEL])


def warmup_llm(model: str):
    """Warmup LLM on startup to avoid cold start latency on first query.

    This sends a simple request to load the model into memory.
    Returns True if successful, False otherwise.
    """
    import requests
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": False,
            },
            timeout=120,  # Model loading can take time
        )
        response.raise_for_status()
        return True
    except requests.exceptions.ConnectionError:
        return False
    except Exception:
        return False

# =============================================================================
# "Less is More" - Embedding-Based Tool Selection
# Paper insight: Pre-filter tools using embeddings, only send relevant ones to LLM
# =============================================================================

import numpy as np
from sentence_transformers import SentenceTransformer

# Pre-computed tool embeddings (computed once at startup)
# Climate weight parameters are set by the LLM based on user context:
#   flood_penalty_deep: 5.0 default, 10.0 for active flooding
#   flood_penalty_shallow: 2.0 default, 4.0 for flooding
#   heat_factor: 0.3 default, 0.5 for hot days / shade seeking
#   shade_factor: 0.3 default, 0.5 for tree shade preference
#   aqi_factor: 0.1 default, 0.5 for respiratory concerns
#   grade_factor: 0.2 default, 0.5 for elderly/mobility-impaired users
#   routing_mode: 'safe' (default) or 'fast'
TOOL_DEFINITIONS = {
    "find_nearest": {
        "description": "Find the single nearest closest resource like hospital clinic pharmacy shelter school fire station police with climate-safe walking route directions flooding heat asthma shade cooling center elderly wheelchair accessible flat",
        "keywords": ["nearest", "closest", "find", "where is", "locate", "emergency", "help", "nearby", "flooding", "hot", "shade", "asthma", "cooling", "elderly", "wheelchair", "accessible", "flat"],
        "params": "resource_type, lat, lon, flood_penalty_deep, heat_factor, shade_factor, aqi_factor, grade_factor"
    },
    "list_resources": {
        "description": "List count inventory enumerate all resources of a type how many are there total number available",
        "keywords": ["list", "how many", "count", "all", "show", "available", "total", "number", "inventory", "enumerate"],
        "params": "resource_type"
    },
    "calculate_route": {
        "description": "Calculate walking route directions path between two locations climate-safe safest low flood risk heat exposure shade trees avoidance evacuation storm weather resilient asthma air quality get to go to elderly wheelchair accessible flat hills avoid steep",
        "keywords": ["route", "walk", "from", "to", "directions", "path", "evacuate", "go", "between", "travel", "safest", "climate", "flood", "heat", "safe", "exposure", "risk", "storm", "resilient", "shade", "trees", "asthma", "air", "breathing", "get to", "elderly", "wheelchair", "accessible", "flat", "hills", "steep"],
        "params": "start_lat, start_lon, end_lat, end_lon, flood_penalty_deep, heat_factor, shade_factor, aqi_factor, grade_factor, routing_mode"
    },
    "generate_isochrone": {
        "description": "Show what resources can residents reach within X minutes walking time reachable area coverage zone radius from a location assess emergency access accessibility response window service area",
        "keywords": ["reach", "minutes", "reachable", "within", "coverage", "area", "time", "radius", "zone", "access", "assess", "accessibility", "residents", "response", "window", "service area", "can reach"],
        "params": "lat, lon, time_limits"
    },
    "find_along_route": {
        "description": "Find resources along a route corridor on the way between two points what is near the path during travel what resources are along",
        "keywords": ["along", "route", "corridor", "between", "on the way", "during", "path", "near route", "along the way", "resources along"],
        "params": "start_lat, start_lon, end_lat, end_lon, resource_types"
    }
}

RESOURCE_TYPES = ["pharmacy", "clinic", "hospital", "fire_station", "police", "school", "library", "community_centre", "place_of_worship", "shelter"]

# =============================================================================
# GBNF Grammars for Type-Safe LLM Output
# These constrain the LLM to output properly typed JSON for each tool
# =============================================================================

# Common grammar components
_GBNF_COMMON = r'''
ws ::= [ \t\n]*
number ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)?
integer ::= "-"? ([0-9] | [1-9] [0-9]*)
string ::= "\"" ([^"\\] | "\\" .)* "\""
'''

# Grammar for tool selection - enforces proper types for all tools
# NOTE: This is the FULL grammar. Use build_dynamic_grammar() to generate
# a grammar constrained to only the embedding-selected tools.
TOOL_SELECTION_GRAMMAR = r'''
root ::= "{" ws "\"name\"" ws ":" ws tool-name ws "," ws "\"arguments\"" ws ":" ws arguments ws "}"

tool-name ::= "\"find_nearest\"" | "\"list_resources\"" | "\"calculate_route\"" | "\"generate_isochrone\"" | "\"find_along_route\""

arguments ::= find-nearest-args | list-resources-args | calculate-route-args | generate-isochrone-args | find-along-route-args

resource-type ::= "\"pharmacy\"" | "\"clinic\"" | "\"hospital\"" | "\"fire_station\"" | "\"police\"" | "\"school\"" | "\"library\"" | "\"community_centre\"" | "\"place_of_worship\"" | "\"shelter\"" | "\"aed\"" | "\"senior_center\"" | "\"cooling_center\""

find-nearest-args ::= "{" ws "\"resource_type\"" ws ":" ws resource-type ws ( "," ws lat-lon-args )? ( "," ws climate-args )* ws "}"

list-resources-args ::= "{" ws "\"resource_type\"" ws ":" ws resource-type ws "}"

calculate-route-args ::= "{" ws start-lat-arg ws "," ws start-lon-arg ws "," ws end-lat-arg ws "," ws end-lon-arg ws ( "," ws climate-args )* ( "," ws routing-mode-arg )? ws "}"

generate-isochrone-args ::= "{" ws lat-arg ws "," ws lon-arg ws ( "," ws time-limits-arg )? ws "}"

find-along-route-args ::= "{" ws start-lat-arg ws "," ws start-lon-arg ws "," ws end-lat-arg ws "," ws end-lon-arg ws ( "," ws resource-types-arg )? ws "}"

lat-lon-args ::= lat-arg ws "," ws lon-arg
lat-arg ::= "\"lat\"" ws ":" ws number
lon-arg ::= "\"lon\"" ws ":" ws number
start-lat-arg ::= "\"start_lat\"" ws ":" ws number
start-lon-arg ::= "\"start_lon\"" ws ":" ws number
end-lat-arg ::= "\"end_lat\"" ws ":" ws number
end-lon-arg ::= "\"end_lon\"" ws ":" ws number

time-limits-arg ::= "\"time_limits\"" ws ":" ws "[" ws integer ( ws "," ws integer )* ws "]"

resource-types-arg ::= "\"resource_types\"" ws ":" ws "[" ws resource-type ( ws "," ws resource-type )* ws "]"

climate-args ::= flood-penalty-arg | heat-factor-arg | shade-factor-arg | aqi-factor-arg | grade-factor-arg
flood-penalty-arg ::= "\"flood_penalty_deep\"" ws ":" ws number
heat-factor-arg ::= "\"heat_factor\"" ws ":" ws number
shade-factor-arg ::= "\"shade_factor\"" ws ":" ws number
aqi-factor-arg ::= "\"aqi_factor\"" ws ":" ws number
grade-factor-arg ::= "\"grade_factor\"" ws ":" ws number

routing-mode-arg ::= "\"routing_mode\"" ws ":" ws ("\"safe\"" | "\"fast\"")

ws ::= [ \t\n]*
number ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)?
integer ::= [0-9] | [1-9] [0-9]*
'''


def build_dynamic_grammar(selected_tools: list[str]) -> str:
    """Build a GBNF grammar constrained to only the selected tools.

    This is critical for the "Less is More" approach - embedding pre-selection
    narrows to top-k tools, and the grammar ENFORCES that the LLM can only
    output one of those tools. This prevents the LLM from hallucinating
    a tool that wasn't in the pre-selected set.

    Args:
        selected_tools: List of tool names from embedding pre-selection

    Returns:
        GBNF grammar string that only allows the selected tools
    """
    # Build the tool-name rule with only selected tools
    tool_name_parts = [f'"\"{t}\""' for t in selected_tools]
    tool_name_rule = "tool-name ::= " + " | ".join(tool_name_parts)

    # Build the arguments rule with only selected tools' argument types
    arg_parts = []
    for t in selected_tools:
        arg_parts.append(f"{t.replace('_', '-')}-args")
    arguments_rule = "arguments ::= " + " | ".join(arg_parts)

    # Assemble the grammar
    grammar = f'''
root ::= "{{" ws "\\"name\\"" ws ":" ws tool-name ws "," ws "\\"arguments\\"" ws ":" ws arguments ws "}}"

{tool_name_rule}

{arguments_rule}

resource-type ::= "\\"pharmacy\\"" | "\\"clinic\\"" | "\\"hospital\\"" | "\\"fire_station\\"" | "\\"police\\"" | "\\"school\\"" | "\\"library\\"" | "\\"community_centre\\"" | "\\"place_of_worship\\"" | "\\"shelter\\"" | "\\"aed\\"" | "\\"senior_center\\"" | "\\"cooling_center\\""

find-nearest-args ::= "{{" ws "\\"resource_type\\"" ws ":" ws resource-type ws ( "," ws lat-lon-args )? ( "," ws climate-args )* ws "}}"

list-resources-args ::= "{{" ws "\\"resource_type\\"" ws ":" ws resource-type ws "}}"

calculate-route-args ::= "{{" ws start-lat-arg ws "," ws start-lon-arg ws "," ws end-lat-arg ws "," ws end-lon-arg ws ( "," ws climate-args )* ( "," ws routing-mode-arg )? ws "}}"

generate-isochrone-args ::= "{{" ws lat-arg ws "," ws lon-arg ws ( "," ws time-limits-arg )? ws "}}"

find-along-route-args ::= "{{" ws start-lat-arg ws "," ws start-lon-arg ws "," ws end-lat-arg ws "," ws end-lon-arg ws ( "," ws resource-types-arg )? ws "}}"

lat-lon-args ::= lat-arg ws "," ws lon-arg
lat-arg ::= "\\"lat\\"" ws ":" ws number
lon-arg ::= "\\"lon\\"" ws ":" ws number
start-lat-arg ::= "\\"start_lat\\"" ws ":" ws number
start-lon-arg ::= "\\"start_lon\\"" ws ":" ws number
end-lat-arg ::= "\\"end_lat\\"" ws ":" ws number
end-lon-arg ::= "\\"end_lon\\"" ws ":" ws number

time-limits-arg ::= "\\"time_limits\\"" ws ":" ws "[" ws integer ( ws "," ws integer )* ws "]"

resource-types-arg ::= "\\"resource_types\\"" ws ":" ws "[" ws resource-type ( ws "," ws resource-type )* ws "]"

climate-args ::= flood-penalty-arg | heat-factor-arg | shade-factor-arg | aqi-factor-arg | grade-factor-arg
flood-penalty-arg ::= "\\"flood_penalty_deep\\"" ws ":" ws number
heat-factor-arg ::= "\\"heat_factor\\"" ws ":" ws number
shade-factor-arg ::= "\\"shade_factor\\"" ws ":" ws number
aqi-factor-arg ::= "\\"aqi_factor\\"" ws ":" ws number
grade-factor-arg ::= "\\"grade_factor\\"" ws ":" ws number

routing-mode-arg ::= "\\"routing_mode\\"" ws ":" ws ("\\"safe\\"" | "\\"fast\\"")

ws ::= [ \\t\\n]*
number ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)?
integer ::= [0-9] | [1-9] [0-9]*
'''
    return grammar

# =============================================================================
# Pre-computed Embeddings Loading (run build_tool_embeddings.py first!)
# =============================================================================

EMBEDDINGS_PATH = os.path.join(os.path.dirname(__file__), "data", "tool_embeddings.npz")

@st.cache_resource
def load_tool_embeddings():
    """Load pre-computed tool embeddings from file (instant startup!)."""
    if not os.path.exists(EMBEDDINGS_PATH):
        st.warning("Tool embeddings not found. Run: python build_tool_embeddings.py")
        return None, None, None

    data = np.load(EMBEDDINGS_PATH, allow_pickle=True)
    tool_names = data['tool_names'].tolist()
    embeddings = data['embeddings']
    model_name = str(data['model_name'])
    return tool_names, embeddings, model_name

@st.cache_resource
def load_embedding_model():
    """Load sentence transformer model for query encoding (cached)."""
    _, _, model_name = load_tool_embeddings()
    if model_name:
        return SentenceTransformer(model_name)
    return SentenceTransformer('all-MiniLM-L6-v2')

def select_tool_by_embedding(query: str, top_k: int = 2) -> list[str]:
    """Select most relevant tools using embedding similarity (no LLM call!)."""
    tool_names, embeddings, _ = load_tool_embeddings()

    if tool_names is None:
        # Fallback: return all tools if embeddings not available
        return list(TOOL_DEFINITIONS.keys())[:top_k]

    model = load_embedding_model()

    # Encode the query
    query_embedding = model.encode(query, normalize_embeddings=True)

    # Compute similarities using matrix multiplication (fast!)
    similarities = np.dot(embeddings, query_embedding)

    # Get top-k indices
    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [tool_names[i] for i in top_indices]


def build_minimal_tool_prompt(selected_tools: list[str]) -> str:
    """Build a minimal prompt with only the selected tools."""
    lines = ["Select ONE tool. Output JSON: {\"name\": \"tool\", \"arguments\": {...}}\n\nTools:"]

    # Tool descriptions to help LLM understand what each tool does
    tool_descriptions = {
        "find_nearest": "find single nearest resource (hospital, pharmacy, shelter, etc.)",
        "list_resources": "list/count all resources of a type",
        "calculate_route": "get walking directions between two locations",
        "generate_isochrone": "show what resources can be reached within X minutes from a location",
        "find_along_route": "find resources along a route between two points",
    }

    for tool in selected_tools:
        info = TOOL_DEFINITIONS[tool]
        desc = tool_descriptions.get(tool, "")
        lines.append(f"- {tool}({info['params']}) - {desc}")
    lines.append(f"\nresource_type options: {'|'.join(RESOURCE_TYPES)}")

    # Critical: Tell LLM when to OMIT resource_types filter for find_along_route
    if "find_along_route" in selected_tools:
        lines.append("""
IMPORTANT for find_along_route: OMIT resource_types to find ALL resources along the route.
Only include resource_types if user asks for specific types (e.g., "pharmacies along route").""")

    # Add tool-specific guidance
    if "generate_isochrone" in selected_tools:
        lines.append("""
For "reach in X minutes" or "what can residents access" queries, use generate_isochrone with time_limits=[5,10,15]""")

    # Add climate parameter guidance for tools that support it
    climate_tools = {"find_nearest", "calculate_route", "compare_routes"}
    if any(t in climate_tools for t in selected_tools):
        lines.append("""
CLIMATE PARAMETERS - Set based on user context:
- If user mentions FLOODING/storm/rain: flood_penalty_deep=10.0
- If user mentions HEAT/hot/cooling/shade/trees: heat_factor=0.5, shade_factor=0.5
- If user mentions ASTHMA/breathing/air quality: aqi_factor=0.5
- If user mentions ELDERLY/wheelchair/walker/mobility/accessible/flat/hills/steep: grade_factor=0.5
- For FAST routes (user wants speed over safety): routing_mode="fast"
- Default: omit climate params for standard safe routing""")
    return "\n".join(lines)


# Fallback prompt with all tools (used if embedding selection fails)
TOOL_SELECTION_PROMPT = """Select ONE tool. Output JSON: {"name": "tool", "arguments": {...}}

Tools:
- find_nearest(resource_type, lat, lon, flood_penalty_deep, heat_factor, shade_factor, aqi_factor, grade_factor)
- list_resources(resource_type)
- calculate_route(start_lat, start_lon, end_lat, end_lon, flood_penalty_deep, heat_factor, shade_factor, aqi_factor, grade_factor, routing_mode)
- generate_isochrone(lat, lon, time_limits)
- find_along_route(start_lat, start_lon, end_lat, end_lon, resource_types)

resource_type options: pharmacy|clinic|hospital|fire_station|police|school|library|community_centre|place_of_worship|shelter

CLIMATE PARAMETERS - Set based on user context:
- If user mentions FLOODING/storm/rain: flood_penalty_deep=10.0
- If user mentions HEAT/hot/cooling/shade/trees: heat_factor=0.5, shade_factor=0.5
- If user mentions ASTHMA/breathing/air quality: aqi_factor=0.5
- If user mentions ELDERLY/wheelchair/walker/mobility/accessible/flat/hills/steep: grade_factor=0.5
- For FAST routes (user wants speed over safety): routing_mode="fast"
- Default: omit climate params for standard safe routing"""

# =============================================================================
# Multi-Step Query Planner
# Key insight: Use variable references ($step1.lat) instead of LLM reproducing outputs
# =============================================================================

MULTI_STEP_PLANNER_PROMPT = """You are a query planner. Analyze if this query requires multiple steps.

If SINGLE step: Output {"multi_step": false, "steps": []}

If MULTIPLE steps needed (e.g., "find X then go to Y", "reach A then find nearest B"):
Output a plan with variable references. Results from step N are available as $stepN.field

Example for "Find nearest SNAP center avoiding floods, then route to nearest cooling center":
{
  "multi_step": true,
  "steps": [
    {"step": 1, "tool": "find_nearest", "args": {"resource_type": "community_centre", "lat": 40.6594, "lon": -73.9126, "flood_penalty_deep": 10.0}, "description": "Find SNAP center avoiding floods"},
    {"step": 2, "tool": "find_nearest", "args": {"resource_type": "shelter", "lat": "$step1.lat", "lon": "$step1.lon"}, "description": "Find cooling center from SNAP location"}
  ]
}

Available tools:
- find_nearest(resource_type, lat, lon, flood_penalty_deep, heat_factor, shade_factor, aqi_factor, grade_factor) -> returns {lat, lon, name, distance_meters, walking_time_minutes}
- calculate_route(start_lat, start_lon, end_lat, end_lon, flood_penalty_deep, heat_factor, shade_factor, aqi_factor, grade_factor, routing_mode) -> returns route with distance, time
- generate_isochrone(lat, lon, time_limits) -> returns reachable areas
- find_along_route(start_lat, start_lon, end_lat, end_lon, resource_types) -> returns POIs along route

resource_type: pharmacy|clinic|hospital|fire_station|police|school|library|community_centre|place_of_worship|shelter

CLIMATE PARAMETERS - Set based on user context:
- FLOODING/storm/rain: flood_penalty_deep=10.0
- HEAT/hot/cooling/shade/trees: heat_factor=0.5, shade_factor=0.5
- ASTHMA/breathing/air quality: aqi_factor=0.5
- ELDERLY/wheelchair/walker/mobility/accessible/flat/hills/steep: grade_factor=0.5
- FAST routes: routing_mode="fast"

Output JSON only."""


def is_multi_step_query(query: str) -> bool:
    """Quick heuristic check if query might need multiple steps."""
    multi_step_indicators = [
        " then ", " after ", " next ", " finally ",
        " and then ", " before going ", " from there ",
        ", then ", "after that", "once I", "when I reach"
    ]
    query_lower = query.lower()
    return any(indicator in query_lower for indicator in multi_step_indicators)


def call_llm_planner(query: str) -> dict:
    """Call LLM to generate a multi-step plan."""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": get_current_model(),
                "messages": [
                    {"role": "system", "content": MULTI_STEP_PLANNER_PROMPT},
                    {"role": "user", "content": query},
                ],
                "stream": False,
                "format": "json",
            },
            timeout=60,
        )
        response.raise_for_status()
        content = response.json().get("message", {}).get("content", "{}")
        return json.loads(content)
    except Exception as e:
        return {"multi_step": False, "error": str(e)}


def resolve_variable_references(args: dict, step_results: dict) -> dict:
    """Replace $stepN.field references with actual values from previous results."""
    resolved = {}
    for key, value in args.items():
        if isinstance(value, str) and value.startswith("$step"):
            # Parse reference like "$step1.lat"
            try:
                parts = value[1:].split(".")  # Remove $ and split
                step_ref = parts[0]  # "step1"
                field = parts[1] if len(parts) > 1 else None  # "lat"

                step_num = int(step_ref.replace("step", ""))
                step_result = step_results.get(step_num, {})

                if field:
                    resolved[key] = step_result.get(field, value)
                else:
                    resolved[key] = step_result
            except (ValueError, IndexError):
                resolved[key] = value  # Keep original if parsing fails
        else:
            resolved[key] = value
    return resolved


def execute_multi_step_plan(plan: dict, engine) -> tuple[list[dict], list[dict]]:
    """Execute a multi-step plan, passing results between steps.

    Returns:
        tuple: (list of results, list of map_data for each step)
    """
    steps = plan.get("steps", [])
    step_results = {}  # Store results keyed by step number
    all_results = []
    all_map_data = []

    for step in steps:
        step_num = step.get("step", len(step_results) + 1)
        tool_name = step.get("tool", "")
        args = step.get("args", {})
        description = step.get("description", f"Step {step_num}")

        # Resolve any variable references from previous steps
        resolved_args = resolve_variable_references(args, step_results)

        # Execute the tool
        result, map_data = execute_tool(tool_name, resolved_args, engine)

        # Store result for future reference
        # Flatten key fields for easy reference
        step_results[step_num] = {
            "lat": result.get("lat", result.get("destination", {}).get("lat") if isinstance(result.get("destination"), dict) else None),
            "lon": result.get("lon", result.get("destination", {}).get("lon") if isinstance(result.get("destination"), dict) else None),
            "name": result.get("name", result.get("destination", {}).get("name") if isinstance(result.get("destination"), dict) else None),
            "distance_meters": result.get("distance_meters", 0),
            "walking_time_minutes": result.get("walking_time_minutes", 0),
            "full_result": result
        }

        all_results.append({
            "step": step_num,
            "description": description,
            "tool": tool_name,
            "args": resolved_args,
            "result": result
        })
        all_map_data.append(map_data)

    return all_results, all_map_data


def format_multi_step_results(results: list[dict]) -> str:
    """Format multi-step results for display."""
    lines = ["**Multi-Step Query Results**\n"]

    for step_result in results:
        step_num = step_result.get("step", "?")
        description = step_result.get("description", "")
        result = step_result.get("result", {})

        lines.append(f"### Step {step_num}: {description}")

        if "error" in result:
            lines.append(f"❌ Error: {result['error']}\n")
        elif "name" in result:
            # find_nearest result
            lines.append(f"✅ **{result.get('name')}**")
            lines.append(f"   📍 {result.get('distance_meters', 0):.0f}m away · 🚶 {result.get('walking_time_minutes', 0):.1f} min walk")
            # Add climate metrics if available
            if "climate_metrics" in result:
                climate = result["climate_metrics"]
                climate_parts = []
                if climate.get("avg_flood_risk", 0) > 0.1:
                    climate_parts.append(f"🌊 Flood: {climate['avg_flood_risk']:.0%}")
                if climate.get("avg_heat_risk", 0) > 0.1:
                    climate_parts.append(f"🌡️ Heat: {climate['avg_heat_risk']:.0%}")
                if climate.get("avg_air_quality_risk", 0) > 0.1:
                    climate_parts.append(f"💨 Air: {climate['avg_air_quality_risk']:.0%}")
                if climate_parts:
                    lines.append(f"   Climate: {' · '.join(climate_parts)}")
            lines.append("")
        elif "success" in result:
            # calculate_route result
            lines.append(f"✅ Route calculated: {result.get('distance_meters', 0):.0f}m · {result.get('walking_time_minutes', 0):.1f} min")
            # Add climate metrics for route
            if "climate_metrics" in result:
                climate = result["climate_metrics"]
                combined = climate.get("avg_climate_risk", 0)
                lines.append(f"   Climate risk: {combined:.0%} (🌊 {climate.get('avg_flood_risk', 0):.0%} · 🌡️ {climate.get('avg_heat_risk', 0):.0%} · 💨 {climate.get('avg_air_quality_risk', 0):.0%})")
            lines.append("")
        else:
            lines.append(f"✅ Completed\n")

    return "\n".join(lines)


def merge_multi_step_map_data(all_map_data: list[dict]) -> dict:
    """Merge map data from multiple steps into a single map display.

    Handles both old format (route_coords) and new format (routes array).
    Draws routes between consecutive step destinations for multi-step queries.
    """
    merged = {
        "routes": [],
        "markers": [],
        "waypoints": [],  # Intermediate stops between steps
    }

    colors = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"]  # Blue, green, amber, red, purple

    for i, map_data in enumerate(all_map_data):
        if not map_data:
            continue

        color = colors[i % len(colors)]

        # Merge routes - handle both formats
        # New format: "routes" array with multiple route alternatives
        if "routes" in map_data and map_data["routes"]:
            # Use recommended route, or first route as fallback
            recommended_name = map_data.get("recommended", "")
            route_to_use = None
            for route in map_data["routes"]:
                if route.get("name") == recommended_name:
                    route_to_use = route
                    break
            if not route_to_use:
                route_to_use = map_data["routes"][0]

            if route_to_use and route_to_use.get("coords"):
                merged["routes"].append({
                    "coords": route_to_use["coords"],
                    "color": color,
                    "label": f"Step {i + 1}: {route_to_use.get('label', 'Route')}"
                })
        # Old format: single "route_coords"
        elif "route_coords" in map_data:
            merged["routes"].append({
                "coords": map_data["route_coords"],
                "color": color,
                "label": f"Step {i + 1}"
            })

        # Merge origin/destination markers
        if "origin" in map_data:
            if i == 0:  # Only use origin from first step
                merged["origin"] = map_data["origin"]
            else:
                # Intermediate origins become waypoints
                merged["waypoints"].append({
                    "coords": map_data["origin"],
                    "label": f"Waypoint {i}",
                    "step": i + 1
                })

        if "destination" in map_data:
            # Track all destinations as potential waypoints
            dest_info = {
                "coords": map_data["destination"],
                "name": map_data.get("dest_name", f"Step {i + 1}"),
                "step": i + 1,
                "is_final": True  # Will be updated if more steps follow
            }
            # Mark previous destinations as not final
            for wp in merged["waypoints"]:
                if wp.get("is_final"):
                    wp["is_final"] = False
            merged["waypoints"].append(dest_info)
            # Always keep last destination
            merged["destination"] = map_data["destination"]
            merged["dest_name"] = map_data.get("dest_name", f"Step {i + 1} destination")

        # Merge isochrones
        if "isochrones" in map_data:
            merged["isochrones"] = map_data["isochrones"]

        # Merge resources_within
        if "resources_within" in map_data:
            merged["resources_within"] = map_data.get("resources_within", [])

        # Merge POIs along route
        if "pois_along_route" in map_data:
            if "pois_along_route" not in merged:
                merged["pois_along_route"] = []
            merged["pois_along_route"].extend(map_data["pois_along_route"])

    return merged

# =============================================================================
# NYC-Specific Emergency Guidance Templates
# =============================================================================

NYC_EMERGENCY_CONTACTS = """
## EMERGENCY CONTACTS
| Service | Contact |
|---------|---------|
| Life-threatening emergencies | **911** |
| City services, cooling centers | **311** |
| Con Edison (power outages) | **1-800-752-6633** |
| NYC Emergency Alerts | **NYC.gov/notifynyc** |
| CB16 CERT (Brownsville) | **(718) 385-0323** |
"""

BROWNSVILLE_RESOURCES = """
## NEARBY RESOURCES IN BROWNSVILLE
- **Brownsville Recreation Center**: 1555 Linden Blvd (cooling center)
- **Stone Avenue Library**: 581 Mother Gaston Blvd
- **Brownsville Multi-Service Family Health Center**: 592 Rockaway Ave
- **CB16 Office**: 444 Thomas S. Boyland St - (718) 385-0323
"""

def get_heat_guidance(flood_risk: float = 0) -> str:
    """NYC official heat emergency guidance."""
    guidance = """
## HEAT EMERGENCY CHECKLIST

### BEFORE DEPARTURE
- [ ] Bring water—drink even if not thirsty
- [ ] Wear light, loose-fitting clothing
- [ ] Check air quality: **dec.ny.gov** (high ozone accompanies heat waves)
- [ ] Confirm destination has AC (most heat deaths occur in homes without AC)

### DURING TRANSIT
- [ ] Avoid strenuous activity, especially 12pm-6pm
- [ ] Take breaks in shade or AC—even a few hours helps
- [ ] Watch for heat illness signs: heavy sweating, muscle cramps, dizziness, headache

### IF CONDITIONS WORSEN
- [ ] Find cooling center: Call **311** or **finder.nyc.gov/coolingcenters**
- [ ] Confusion + hot/dry skin + rapid pulse = **Call 911** (heat stroke)
- [ ] Code Red: Any shelter accepts people in heat distress
"""
    if flood_risk > 0.2:
        guidance += """
### ⚠️ COMBINED HEAT + FLOOD RISK
- [ ] Avoid flooded underpasses—heat + standing water = dangerous conditions
- [ ] Flash flooding can occur during summer storms
"""
    return guidance


def get_flood_guidance(heat_risk: float = 0) -> str:
    """NYC official flood emergency guidance."""
    guidance = """
## FLOOD EMERGENCY CHECKLIST

### BEFORE DEPARTURE
- [ ] This route avoids low-elevation flood-prone areas where possible
- [ ] Charge phone; have backup battery
- [ ] Know your evacuation zone: **NYC.gov/knowyourzone**

### DURING TRANSIT
- [ ] **"Turn Around, Don't Drown"**—never walk through moving water
- [ ] 6 inches of moving water can knock you down
- [ ] Avoid underpasses and subway entrances where water collects
- [ ] Stay away from downed power lines

### IF CONDITIONS WORSEN
- [ ] Move to higher ground immediately
- [ ] If trapped, **call 911**
- [ ] Do NOT enter basements or below-grade spaces
"""
    if heat_risk > 0.2:
        guidance += """
### ⚠️ COMBINED FLOOD + HEAT RISK
- [ ] Post-flood conditions can be humid and hot—stay hydrated
- [ ] Mold grows quickly after flooding—avoid prolonged exposure
"""
    return guidance


def get_blackout_guidance() -> str:
    """NYC official blackout emergency guidance."""
    return """
## BLACKOUT EMERGENCY CHECKLIST

### BEFORE DEPARTURE
- [ ] Route prioritizes ground-floor accessible resources
- [ ] Elevators will fail in high-rises—plan for stairs
- [ ] Charge all devices; bring flashlight

### DURING TRANSIT
- [ ] Traffic signals may be out—cross carefully
- [ ] Subway service likely suspended
- [ ] Electronic door locks may not work

### IF CONDITIONS WORSEN
- [ ] Report outages: **Con Edison 1-800-752-6633**
- [ ] Help seniors/disabled descend from upper floors
- [ ] Never use generators indoors (CO poisoning kills)
"""


def get_general_guidance() -> str:
    """General emergency preparedness guidance."""
    return """
## GENERAL EMERGENCY CHECKLIST

### BEFORE DEPARTURE
- [ ] Check weather conditions: **weather.gov**
- [ ] Tell someone your route and expected arrival time
- [ ] Charge phone; bring water and ID

### DURING TRANSIT
- [ ] Follow the recommended climate-safe route
- [ ] Stay aware of surroundings
- [ ] If conditions change, seek shelter immediately

### IF CONDITIONS WORSEN
- [ ] Find nearest sturdy building or shelter
- [ ] **Call 911** for life-threatening emergencies
- [ ] **Call 311** for city services and information
"""


def detect_scenario_type(climate: dict, user_query: str) -> str:
    """Detect emergency scenario type from climate data and query."""
    query_lower = user_query.lower()
    flood_risk = climate.get("avg_flood_risk", 0)
    heat_risk = climate.get("avg_heat_risk", 0)

    # Check query for explicit mentions
    if any(word in query_lower for word in ["blackout", "power outage", "no power", "electricity"]):
        return "blackout"
    if any(word in query_lower for word in ["heat", "hot", "cooling", "temperature", "heat wave"]):
        return "heat"
    if any(word in query_lower for word in ["flood", "rain", "storm", "water", "hurricane"]):
        return "flood"

    # Detect from risk metrics
    if flood_risk > 0.4:
        return "flood"
    if heat_risk > 0.4:
        return "heat"
    if flood_risk > 0.2 and heat_risk > 0.2:
        return "combined"
    if flood_risk > 0.2:
        return "flood"
    if heat_risk > 0.2:
        return "heat"

    return "general"


# =============================================================================
# Code-Based Report Generation (No LLM needed - much faster!)
# =============================================================================

def generate_route_action_plan(result: dict, user_query: str) -> str:
    """Generate Emergency Action Plan from route data with NYC-specific guidance."""
    dest = result.get("destination", {})
    dest_name = dest.get("name", "Destination") if isinstance(dest, dict) else "Destination"
    distance = result.get("distance_meters", 0)
    time_min = result.get("walking_time_minutes", 0)
    metrics = result.get("route_metrics", {})
    climate = result.get("climate_metrics", {})

    terrain = metrics.get("difficulty", "unknown")
    elev_gain = metrics.get("elevation_gain_m", 0)

    # Climate risk assessment
    flood_risk = climate.get("avg_flood_risk", 0)
    heat_risk = climate.get("avg_heat_risk", 0)
    air_quality_risk = climate.get("avg_air_quality_risk", 0)
    flood_exposure = climate.get("flood_exposure_m", 0)
    climate_avoided = climate.get("climate_avoided_m", 0)
    combined_risk = climate.get("avg_climate_risk", 0)

    # Determine scenario and risk level
    scenario = detect_scenario_type(climate, user_query)
    scenario_labels = {
        "heat": "🌡️ EXTREME HEAT",
        "flood": "🌊 FLOOD WARNING",
        "blackout": "⚡ POWER OUTAGE",
        "combined": "⚠️ COMBINED HEAT + FLOOD",
        "general": "📋 GENERAL EMERGENCY"
    }
    scenario_label = scenario_labels.get(scenario, "📋 GENERAL EMERGENCY")

    risk_level = "🟢 LOW"
    if combined_risk > 0.6 or flood_risk > 0.4 or heat_risk > 0.4:
        risk_level = "🔴 HIGH"
    elif combined_risk > 0.4 or flood_risk > 0.2 or heat_risk > 0.2:
        risk_level = "🟡 MODERATE"
    elif combined_risk > 0.2:
        risk_level = "🟠 ELEVATED"

    # Build the report
    report = f"""
---
# 📋 ACTION PLAN REPORT

## MISSION
| Field | Value |
|-------|-------|
| **Destination** | {dest_name} |
| **Distance** | {distance:.0f}m |
| **Walking Time** | {time_min:.1f} min |
| **Elevation** | +{elev_gain:.0f}m climb |
| **Scenario** | {scenario_label} |
| **Risk Level** | {risk_level} |

## ROUTE INTELLIGENCE
| Climate Metric | Value |
|----------------|-------|
| **Combined Climate Risk** | {combined_risk:.0%} |
| Flood Risk | {flood_risk:.0%} ({flood_exposure:.0f}m exposed) |
| Heat Risk | {heat_risk:.0%} |
| Air Quality Risk | {air_quality_risk:.0%} |
| Terrain | {terrain.title()} |
"""

    # Add climate-safe route note if applicable
    if climate_avoided > 0:
        report += f"""
### ✓ CLIMATE-SAFE ROUTE SELECTED
This route avoids **{climate_avoided:.0f}m** of high-risk streets.
"""

    # Add scenario-specific guidance
    if scenario == "heat":
        report += get_heat_guidance(flood_risk)
    elif scenario == "flood":
        report += get_flood_guidance(heat_risk)
    elif scenario == "blackout":
        report += get_blackout_guidance()
    elif scenario == "combined":
        report += get_heat_guidance(flood_risk)
        report += get_flood_guidance(heat_risk)
    else:
        report += get_general_guidance()

    # Add emergency contacts and local resources
    report += NYC_EMERGENCY_CONTACTS
    report += BROWNSVILLE_RESOURCES
    report += "\n---"

    return report


def generate_isochrone_report(result: dict, user_query: str) -> str:
    """Generate Coverage Assessment from isochrone data with NYC-specific guidance."""
    isochrones = result.get("isochrones", [])
    resources = result.get("resources_within", [])

    # Categorize resources by time
    immediate = [r for r in resources if r.get("walking_time_minutes", 99) <= 5]
    short_term = [r for r in resources if 5 < r.get("walking_time_minutes", 99) <= 10]
    extended = [r for r in resources if 10 < r.get("walking_time_minutes", 99) <= 15]

    # Find critical resource types
    types_found = set(r.get("type", "") for r in resources)
    critical_types = {"hospital", "clinic", "fire_station", "police", "shelter"}
    missing = critical_types - types_found

    # Find cooling centers specifically
    cooling_centers = [r for r in resources if "cooling" in r.get("name", "").lower() or r.get("type") == "community_centre"]

    report = f"""
---
# 📋 EMERGENCY COVERAGE ASSESSMENT

## REACHABILITY ZONES
"""
    for iso in isochrones:
        emoji = {"5": "🟢", "10": "🟡", "15": "🟠"}.get(str(iso.get("time_min")), "⚪")
        report += f"- {emoji} **{iso.get('time_min')} min**: {iso.get('node_count', 0)} intersections reachable\n"

    report += f"""
## RESOURCES BY PRIORITY

### 🟢 IMMEDIATE (0-5 min) - {len(immediate)} resources
"""
    for r in immediate[:5]:
        report += f"- {r.get('name')} ({r.get('type')}) - {r.get('walking_time_minutes', 0):.1f} min\n"

    report += f"""
### 🟡 SHORT-TERM (5-10 min) - {len(short_term)} resources
"""
    for r in short_term[:5]:
        report += f"- {r.get('name')} ({r.get('type')}) - {r.get('walking_time_minutes', 0):.1f} min\n"

    report += f"""
### 🟠 EXTENDED (10-15 min) - {len(extended)} resources
"""
    for r in extended[:5]:
        report += f"- {r.get('name')} ({r.get('type')}) - {r.get('walking_time_minutes', 0):.1f} min\n"

    report += f"""
## COVERAGE ASSESSMENT

| Assessment | Status |
|------------|--------|
| **Total Resources** | {len(resources)} within 15 min |
| **Critical Services** | {len(critical_types - missing)}/5 covered |
| **Gaps** | {', '.join(missing) if missing else '✓ All covered'} |
| **Cooling Centers** | {len(cooling_centers)} nearby |

## NYC HOUSEHOLD EMERGENCY CHECKLIST
- [ ] Save nearest clinic/hospital address
- [ ] Know your evacuation zone: **NYC.gov/knowyourzone**
- [ ] Know 2 evacuation routes from your location
- [ ] Keep emergency kit ready (water, flashlight, phone charger, medications)
- [ ] Sign up for alerts: **NYC.gov/notifynyc**
- [ ] Share this plan with family members

## HEAT EMERGENCY RESOURCES
- [ ] Nearest cooling center: Call **311** or **finder.nyc.gov/coolingcenters**
- [ ] Libraries and community centers often serve as cooling centers
- [ ] Code Red: Any shelter accepts people in heat distress
"""
    report += NYC_EMERGENCY_CONTACTS
    report += BROWNSVILLE_RESOURCES
    report += "\n---"
    return report


def generate_corridor_report(result: dict, user_query: str) -> str:
    """Generate Evacuation Corridor Report from along-route data with NYC-specific guidance."""
    pois = result.get("pois_found", [])
    buffer = result.get("buffer_meters", 100)
    poi_count = result.get("poi_count", len(pois))
    climate = result.get("climate_metrics", {})

    # Extract climate metrics
    flood_risk = climate.get("avg_flood_risk", 0)
    heat_risk = climate.get("avg_heat_risk", 0)
    air_quality_risk = climate.get("avg_air_quality_risk", 0)
    combined_risk = climate.get("avg_climate_risk", 0)

    if not pois:
        report = f"""
---
# 📋 EVACUATION CORRIDOR ANALYSIS

## ASSESSMENT
| Field | Value |
|-------|-------|
| **Resources Found** | 0 within {buffer}m of route |
| **Recommendation** | Expand search or try alternate route |

## NYC EMERGENCY GUIDANCE
If no resources found along your route:
- [ ] Try a wider search buffer (200-300m)
- [ ] Check isochrone analysis for area coverage
- [ ] Consider alternate evacuation routes
- [ ] Call **311** for nearest cooling center or shelter
- [ ] Know your evacuation zone: **NYC.gov/knowyourzone**
"""
        report += NYC_EMERGENCY_CONTACTS
        report += BROWNSVILLE_RESOURCES
        report += "\n---"
        return report

    # Group by type
    by_type = {}
    for poi in pois:
        t = poi.get("type", "other")
        if t not in by_type:
            by_type[t] = []
        by_type[t].append(poi)

    # Identify critical waypoints
    shelters = [p for p in pois if p.get("type") in ["shelter", "community_centre"]]
    medical = [p for p in pois if p.get("type") in ["hospital", "clinic", "pharmacy"]]
    emergency = [p for p in pois if p.get("type") in ["fire_station", "police"]]

    # Build climate section if available
    climate_section = ""
    if climate:
        climate_section = f"""
## ROUTE CLIMATE ASSESSMENT
| Climate Metric | Value |
|----------------|-------|
| **Combined Climate Risk** | {combined_risk:.0%} |
| Flood Risk | {flood_risk:.0%} |
| Heat Risk | {heat_risk:.0%} |
| Air Quality Risk | {air_quality_risk:.0%} |
"""

    report = f"""
---
# 📋 EVACUATION CORRIDOR ANALYSIS

## CORRIDOR SUMMARY
| Field | Value |
|-------|-------|
| **Buffer Width** | {buffer}m each side |
| **Total Resources** | {poi_count} facilities |
| **Shelters/Centers** | {len(shelters)} |
| **Medical Facilities** | {len(medical)} |
| **Emergency Services** | {len(emergency)} |
{climate_section}
## WAYPOINTS ALONG ROUTE
| # | Resource | Type | Distance |
|---|----------|------|----------|
"""
    for i, poi in enumerate(pois[:10], 1):
        report += f"| {i} | {poi.get('name', 'Unknown')[:30]} | {poi.get('type')} | {poi.get('distance_from_route_m', 0):.0f}m |\n"

    if len(pois) > 10:
        report += f"| ... | *{len(pois) - 10} more resources* | | |\n"

    report += f"""
## RESOURCES BY TYPE
"""
    for rtype, items in by_type.items():
        emoji = {"hospital": "🏥", "clinic": "🏥", "pharmacy": "💊", "shelter": "🏠",
                 "fire_station": "🚒", "police": "🚔", "community_centre": "🏛️",
                 "library": "📚", "school": "🏫"}.get(rtype, "📍")
        report += f"- {emoji} **{rtype}**: {len(items)} available\n"

    report += f"""
## NYC EVACUATION CORRIDOR CHECKLIST
- [ ] Note waypoint locations before departing
- [ ] Identify which facilities can serve as shelter points
- [ ] Know your evacuation zone: **NYC.gov/knowyourzone**
- [ ] Share corridor plan with family/group members
- [ ] Have backup route in mind if primary is blocked

## IF CONDITIONS WORSEN EN ROUTE
- [ ] Seek nearest waypoint shelter immediately
- [ ] **"Turn Around, Don't Drown"**—never walk through moving water
- [ ] Call **911** for life-threatening emergencies
- [ ] Call **311** for city services and shelter locations
"""
    report += NYC_EMERGENCY_CONTACTS
    report += BROWNSVILLE_RESOURCES
    report += "\n---"
    return report


def generate_multi_step_action_plan(all_results: list[dict], user_query: str) -> str:
    """Generate Action Plan for multi-step queries (e.g., find shelter then hospital)."""

    # Calculate totals
    total_distance = 0
    total_time = 0
    step_summaries = []

    for step_result in all_results:
        step_num = step_result.get("step", "?")
        description = step_result.get("description", "")
        result = step_result.get("result", {})
        tool = step_result.get("tool", "")

        step_info = {
            "step": step_num,
            "description": description,
            "tool": tool,
        }

        if "error" in result:
            step_info["status"] = "❌ Error"
            step_info["detail"] = result.get("error", "Unknown error")
        elif "name" in result:
            # find_nearest result
            name = result.get("name", "Unknown")
            dist = result.get("distance_meters", 0)
            time_m = result.get("walking_time_minutes", 0)
            total_distance += dist
            total_time += time_m
            step_info["status"] = "✅ Found"
            step_info["name"] = name
            step_info["distance"] = dist
            step_info["time"] = time_m
            step_info["climate"] = result.get("climate_metrics", {})
        elif "success" in result:
            # calculate_route result
            dist = result.get("distance_meters", 0)
            time_m = result.get("walking_time_minutes", 0)
            total_distance += dist
            total_time += time_m
            step_info["status"] = "✅ Route"
            step_info["distance"] = dist
            step_info["time"] = time_m
            step_info["climate"] = result.get("climate_metrics", {})
        else:
            step_info["status"] = "✅ Completed"

        step_summaries.append(step_info)

    # Build the report
    report = f"""
---
# 📋 MULTI-STEP ACTION PLAN

## MISSION OVERVIEW
**Query:** {user_query}

| Metric | Value |
|--------|-------|
| **Total Steps** | {len(step_summaries)} |
| **Total Distance** | {total_distance:.0f}m |
| **Total Walking Time** | {total_time:.1f} min |

## STEP-BY-STEP EXECUTION
"""

    for step_info in step_summaries:
        step_num = step_info["step"]
        desc = step_info["description"]
        status = step_info["status"]

        report += f"\n### Step {step_num}: {desc}\n"
        report += f"**Status:** {status}\n"

        if "name" in step_info:
            report += f"- **Found:** {step_info['name']}\n"
        if "distance" in step_info:
            report += f"- **Distance:** {step_info['distance']:.0f}m\n"
        if "time" in step_info:
            report += f"- **Walking Time:** {step_info['time']:.1f} min\n"

        climate = step_info.get("climate", {})
        if climate:
            heat = climate.get("avg_heat_risk", 0)
            flood = climate.get("avg_flood_risk", 0)
            aqi = climate.get("avg_air_quality_risk", 0)
            if heat > 0 or flood > 0 or aqi > 0:
                report += f"- **Climate:** 🌡️ Heat: {heat:.0%} · 🌊 Flood: {flood:.0%} · 💨 Air: {aqi:.0%}\n"

        if "detail" in step_info:
            report += f"- **Detail:** {step_info['detail']}\n"

    # Risk summary
    all_climate = [s.get("climate", {}) for s in step_summaries if s.get("climate")]
    if all_climate:
        avg_heat = sum(c.get("avg_heat_risk", 0) for c in all_climate) / len(all_climate)
        avg_flood = sum(c.get("avg_flood_risk", 0) for c in all_climate) / len(all_climate)
        avg_aqi = sum(c.get("avg_air_quality_risk", 0) for c in all_climate) / len(all_climate)

        risk_level = "🟢 LOW"
        if avg_heat > 0.6 or avg_flood > 0.4:
            risk_level = "🔴 HIGH"
        elif avg_heat > 0.4 or avg_flood > 0.2:
            risk_level = "🟡 MODERATE"

        report += f"""
## JOURNEY RISK ASSESSMENT
| Risk Type | Average |
|-----------|---------|
| 🌡️ Heat Risk | {avg_heat:.0%} |
| 🌊 Flood Risk | {avg_flood:.0%} |
| 💨 Air Quality Risk | {avg_aqi:.0%} |
| **Overall Risk Level** | {risk_level} |
"""

    # Add safety recommendations based on query content
    report += """
## SAFETY RECOMMENDATIONS
"""
    query_lower = user_query.lower()
    if "flood" in query_lower or "storm" in query_lower:
        report += "- 🌊 **Flooding:** Avoid flood zones. Turn Around, Don't Drown!\n"
    if "heat" in query_lower or "hot" in query_lower:
        report += "- 💧 **Hydration:** Bring water, take rest breaks in shade\n"
    if "elderly" in query_lower or "grandmother" in query_lower or "grandfather" in query_lower:
        report += "- 👴 **Mobility:** Take frequent breaks, avoid rushing\n"
    report += "- 📍 **Navigation:** Confirm each waypoint before proceeding to next\n"
    report += "- 📱 **Communication:** Share your plan with someone\n"

    report += """
## NYC EMERGENCY CHECKLIST
- [ ] 📱 Phone charged for emergencies
- [ ] 💧 Water bottle (especially in heat)
- [ ] 💊 Medications if needed
- [ ] 🗺️ Know evacuation zone: **NYC.gov/knowyourzone**
- [ ] 📢 Sign up for alerts: **NYC.gov/notifynyc**
"""

    report += NYC_EMERGENCY_CONTACTS
    report += BROWNSVILLE_RESOURCES
    report += "\n---"

    return report


# =============================================================================
# LLM Prompts for Action Plan Generation (NYC-Specific)
# =============================================================================

ROUTE_EXPLANATION_PROMPT = """You are an NYC Emergency Preparedness Analyst for Brownsville, Brooklyn. Generate a detailed ACTION PLAN REPORT from the route data.

REQUIRED OUTPUT STRUCTURE (you MUST include ALL these sections):

## 🚶 1. ROUTE SUMMARY TABLE (REQUIRED)
| Metric | Value |
|--------|-------|
| 📏 Distance | [X] meters |
| ⏱️ Walking Time | [X] minutes |
| 🛣️ Recommended Route | [name] |

## 🌡️ 2. CLIMATE RISK ASSESSMENT TABLE (REQUIRED - MUST include ALL 4 metrics)
| Risk Type | Value | Level |
|-----------|-------|-------|
| 🌳 Shade Coverage | [avg_tree_coverage as %] | [emoji] [level] |
| 🌊 Flood Risk | [avg_flood_risk as %] | [emoji] [level] |
| ☀️ Heat Vulnerability | [avg_heat_risk as %] | [emoji] [level] |
| 💨 Air Quality Risk | [avg_air_quality_risk as %] | [emoji] [level] |
| 🌊 Flood Exposure | [flood_exposure_m] meters in flood zones | |

CRITICAL - CLIMATE DATA INTERPRETATION:
- avg_tree_coverage: 0-1 scale where HIGHER IS BETTER (more shade = safer in heat)
  * < 0.3 (under 30%) = 🔴 POOR SHADE - dangerous in heat, seek shade
  * 0.3-0.6 (30-60%) = 🟡 MODERATE SHADE - some protection
  * > 0.6 (over 60%) = 🟢 GOOD SHADE - comfortable walk
  * ALWAYS display this as "Shade Coverage: X%" with emoji rating
- avg_heat_risk: 0-1 where HIGHER IS WORSE (Heat Vulnerability Index)
- avg_air_quality_risk: 0-1 where HIGHER IS WORSE
- avg_flood_risk: 0-1 where HIGHER IS WORSE
- flood_exposure_m: meters of route through flood zones (0 is best)

## ⚠️ 3. SAFETY RECOMMENDATIONS (REQUIRED)
Use emoji bullets for ALL recommendations based on climate data:
- 💧 Hydration: "Bring water, stay hydrated" (if heat risk > 0.5)
- 🌳 Shade: "Seek shaded rest stops" (if shade coverage < 40%)
- 🌊 Flooding: "Avoid flooded areas, X meters in flood zones" (if flood_exposure > 0)
- 😷 Air Quality: "Wear mask if sensitive" (if air quality risk > 0.5)
- 👴 Elderly/Mobility: "Take frequent breaks" (always for vulnerable populations)
- 🏥 Medical: "Nearest hospital/clinic is X" (always include)

## ✅ 4. NYC EMERGENCY CHECKLIST
Use checkbox format with emojis:
- [ ] 📱 Phone charged for emergencies
- [ ] 💧 Water bottle (especially in heat)
- [ ] 🧢 Sun protection (hat, sunscreen)
- [ ] 💊 Medications if needed
- [ ] 🗺️ Know alternate routes

## 📞 5. EMERGENCY CONTACTS
| Service | Contact |
|---------|---------|
| 🚨 Emergency | 911 |
| 🏙️ NYC Services | 311 |
| 🆘 CB16 CERT | (718) 385-0323 |
| ❄️ Cooling Centers | Call 311 |

FORMATTING RULES:
- Use markdown tables with clear headers
- Use LARGE VISUAL EMOJI throughout for quick scanning:
  * 🟢 = Low Risk / Good / Safe
  * 🟡 = Moderate / Caution
  * 🟠 = Elevated / Warning
  * 🔴 = High Risk / Danger / Poor
- Today's date is {date}
- NEVER use placeholders - use actual data from the JSON
- Make report SCANNABLE - emergencies require quick info

BROWNSVILLE RESOURCES:
- 🏢 Brownsville Recreation Center: 1555 Linden Blvd (cooling center)
- 📚 Stone Avenue Library: 581 Mother Gaston Blvd
- 🚒 CB16 CERT: (718) 385-0323"""

ISOCHRONE_EXPLANATION_PROMPT = """You are an NYC Emergency Preparedness Analyst. Generate an EMERGENCY COVERAGE ASSESSMENT from the reachability data.

## 🗺️ 1. REACHABILITY ZONES
Use emoji time indicators:
- 🟢 **0-5 min**: [list resources] - IMMEDIATE access
- 🟡 **5-10 min**: [list resources] - SHORT-TERM access
- 🟠 **10-15 min**: [list resources] - EXTENDED access

## 📍 2. RESOURCES BY CATEGORY
| Type | Count | Nearest | Walk Time |
|------|-------|---------|-----------|
| 🏥 Healthcare | X | [name] | X min |
| 🏠 Shelters | X | [name] | X min |
| 🚒 Fire/Police | X | [name] | X min |
| 💊 Pharmacy | X | [name] | X min |

## ⚠️ 3. COVERAGE GAPS
Flag missing critical services with 🔴

## ✅ 4. NYC HOUSEHOLD CHECKLIST
- [ ] 🗺️ Know your evacuation zone: NYC.gov/knowyourzone
- [ ] 📱 Sign up for alerts: NYC.gov/notifynyc
- [ ] ❄️ Nearest cooling center: Call 311
- [ ] 📞 CB16 CERT: (718) 385-0323

Use actual resource names and walking times from the data."""

ALONG_ROUTE_EXPLANATION_PROMPT = """You are an NYC Emergency Preparedness Analyst. Generate an EVACUATION CORRIDOR REPORT from the route corridor data.

## 🛣️ 1. CORRIDOR SUMMARY
| Metric | Value |
|--------|-------|
| 📏 Buffer Width | X meters |
| 📍 Resources Found | X total |
| 🏥 Healthcare | X |
| 🏠 Shelters | X |

## 📍 2. WAYPOINTS TABLE
| Resource | Type | Distance from Route |
|----------|------|---------------------|
| [name] | 🏥/🏠/💊 | X meters |

## ⚠️ 3. NYC EVACUATION GUIDANCE
- [ ] 🗺️ Know your zone: NYC.gov/knowyourzone
- [ ] 🌊 "Turn Around, Don't Drown"—never walk through moving water
- [ ] 🚨 If trapped, call 911
- [ ] ⚡ Power issues: Con Edison 1-800-752-6633

## 📞 4. EMERGENCY CONTACTS
| Service | Contact |
|---------|---------|
| 🚨 Emergency | 911 |
| 🏙️ NYC Services | 311 |
| 🆘 CB16 CERT | (718) 385-0323 |

If NO resources found:
- 🔍 Recommend wider search buffer
- 📞 Call 311 for nearest resources
- 🗺️ Check NYC.gov/knowyourzone

Use actual data provided. Be specific with names and distances."""

MULTI_STEP_EXPLANATION_PROMPT = """You are an NYC Emergency Preparedness Analyst. Generate a MULTI-STEP EMERGENCY ACTION PLAN from the sequential query results.

Include:
1. MISSION OVERVIEW: What needs to be accomplished across all steps
2. STEP-BY-STEP EXECUTION: For each step, summarize key finding and action
3. TOTAL JOURNEY: Combined distance, time, climate risk assessment
4. NYC COORDINATION CHECKLIST:
   - [ ] Know your evacuation zone: NYC.gov/knowyourzone
   - [ ] Sign up for alerts: NYC.gov/notifynyc
   - [ ] Waypoint confirmations
   - [ ] Contingency if conditions worsen

5. EMERGENCY CONTACTS:
   - 911: Life-threatening emergencies
   - 311: City services, cooling centers
   - CB16 CERT: (718) 385-0323

Use actual data from each step. Be specific about locations, distances, and times."""

# =============================================================================
# Example Queries by Persona - Climate-Aware Emergency Routing
# =============================================================================
# These queries have been tested and validated with 80%+ success rate in E2E tests.
# Mix of NYCHA housing names and street addresses from places.csv for realistic scenarios.

# CERT / Emergency Response Team - Evacuation & Corridor Analysis
CERT_EXAMPLES = [
    # find_along_route - 24 POIs found in test
    "What resources are along the evacuation route from Van Dyke Houses to Betsy Head Park?",
    # generate_isochrone - 20 resources found
    "Show CERT response coverage from Betsy Head Park - 10 minute window",
    # calculate_route with flood params
    "Emergency response route from FDNY Rescue Company 2 to Betsy Head Park during flood conditions",
    # calculate_route - 565m, 7.5min
    "CERT deployment - fastest route from FDNY Engine 283 Division 15 to 753 Thomas S. Boyland Street",
]

# Urban Planner / Community Board - Coverage & Access Analysis
PLANNING_EXAMPLES = [
    # generate_isochrone - 20 resources
    "What resources can residents of 457 Blake Avenue reach in 10 minutes?",
    # generate_isochrone - multi-time analysis
    "Assess emergency access coverage from Marcus Garvey Houses in 5, 10, 15 minutes",
    # generate_isochrone - 20 resources
    "What emergency resources are within 15 minutes walking from 663 Mother Gaston Blvd?",
]

# Healthcare / Social Worker - Patient Transport & Access
HEALTHCARE_EXAMPLES = [
    # calculate_route - 431m, 5.7min with heat/shade params
    "It's 98 degrees and my elderly father needs to walk to Brookdale Hospital Medical Center from 899 Saratoga Avenue",
    # calculate_route - 2258m, 30.1min with AQI params
    "My patient has asthma - what's the best air quality route from 424 Mother Gaston Blvd to Brookdale Hospital Medical Center?",
    # find_nearest - 250m
    "Find the closest clinic to 35 Newport Street",
    # find_nearest - 589m
    "Where is the nearest hospital from 867 Saratoga Avenue?",
]

# Resident / Family - Emergency & Vulnerable Population Support
RESIDENT_EXAMPLES = [
    # calculate_route - 1746m, 23.3min with heat params
    "I need to get my elderly mother to Brookdale Hospital Medical Center from 177 Chester Street during this heat wave",
    # find_nearest - 723m
    "Where is the nearest shelter from 550 Saratoga Avenue?",
    # find_nearest - 174m
    "Find the nearest cooling center from 456 Sutter Avenue during this heat wave",
    # calculate_route - 93m, 1.2min
    "Heat wave alert - need a shaded route from 45 Newport Street to Lincoln Terrace Park for my grandmother",
]

# Multi-step planning with climate awareness
MULTI_STEP_EXAMPLES = [
    "Find the nearest shelter from Howard Houses, then find the closest hospital from there",
]

# Climate-safe routing (showcase climate features)
CLIMATE_EXAMPLES = [
    # calculate_route with flood params - 687m, 9.2min
    "Storm surge warning - route from 360 Legion Street to Brookdale Hospital Medical Center avoiding flood zones",
    # calculate_route with AQI params - 595m, 7.9min
    "I have COPD and need to walk to BROWNSVILLE CHILD HEALTH CLINIC from 255 Legion Street - find a route with good air quality",
    # calculate_route - 372m, 5.0min
    "My grandmother has difficulty breathing. What's the safest route from 1413 Pitkin Avenue to RALPH AVENUE HEALTH CENTER?",
    # calculate_route - 1049m, 14.0min
    "Route from 1728 Pitkin Avenue to Betsy Head Park",
]

# Multilingual queries (Spanish, Haitian Creole - common languages in Brownsville)
# These demonstrate the app's ability to understand queries in multiple languages
MULTILINGUAL_EXAMPLES = [
    # Spanish find_nearest - 967m
    "¿Dónde está el hospital más cercano de 122 Dumont Avenue?",
    # Spanish find_nearest - 555m
    "¿Dónde está el refugio más cercano de Howard Houses? Hay una tormenta fuerte.",
    # Spanish calculate_route - 689m, 9.2min
    "Ruta segura desde 540 Chester Street hasta Brookdale Hospital Medical Center durante la inundación",
    # Haitian Creole find_nearest - 207m
    "Pitit mwen malad - ki klinik ki pi pre 189 Dumont Avenue?",
    # Haitian Creole find_nearest - 2096m
    "Ki lopital ki pi pre 333 Dumont Avenue?",
    # Spanish generate_isochrone - 20 resources
    "¿Qué recursos están a 10 minutos caminando de 651 Mother Gaston Boulevard?",
]

# Combined sample list for random display
SAMPLE_QUERIES = CERT_EXAMPLES + PLANNING_EXAMPLES + HEALTHCARE_EXAMPLES + RESIDENT_EXAMPLES + CLIMATE_EXAMPLES + MULTILINGUAL_EXAMPLES

# =============================================================================
# LLM Helpers
# =============================================================================

def call_llm_tool_selection(query: str, model: str, use_embeddings: bool = True, use_grammar: bool = True, original_query: str = None) -> dict:
    """Call LLM to select appropriate tool.

    "Less is More" approach: Use embeddings to pre-filter to top-k tools,
    then send only those to the LLM. This reduces context size and improves
    accuracy + speed.

    IMPORTANT: When use_embeddings=True and use_grammar=True, we generate a
    DYNAMIC grammar that only allows the embedding-selected tools. This prevents
    the LLM from hallucinating tools that weren't in the pre-selected set.

    Args:
        query: User query to process (may be geocoded with lat/lon)
        model: Model name to use
        use_embeddings: Whether to use embedding-based tool pre-filtering
        use_grammar: Whether to use GBNF grammar for type-safe output
        original_query: Original user query before geocoding (used for embedding selection)
                       If None, uses query parameter for embeddings too
    """
    try:
        # Step 1: Use embeddings to select top-k most relevant tools
        # Use original_query for embedding selection if provided (preserves semantic meaning
        # before geocoding replaces location names with lat/lon coordinates)
        selected_tools = None
        if use_embeddings:
            embedding_query = original_query if original_query else query
            selected_tools = select_tool_by_embedding(embedding_query, top_k=2)
            system_prompt = build_minimal_tool_prompt(selected_tools)
        else:
            system_prompt = TOOL_SELECTION_PROMPT

        # Step 2: Build request with optional GBNF grammar constraint
        request_json = {
            "model": get_current_model(),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ],
            "stream": False,
            "format": "json",
        }

        # Add GBNF grammar for type-safe output
        # CRITICAL: When using embeddings, use dynamic grammar to ENFORCE that the
        # LLM can only output tools from the embedding-selected set.
        if use_grammar:
            if use_embeddings and selected_tools:
                # Dynamic grammar constrained to selected tools only
                grammar = build_dynamic_grammar(selected_tools)
            else:
                # Full grammar with all tools
                grammar = TOOL_SELECTION_GRAMMAR
            request_json["options"] = {
                "grammar": grammar
            }

        # Step 3: Call LLM with reduced tool set
        response = requests.post(
            OLLAMA_URL,
            json=request_json,
            timeout=60,
        )
        response.raise_for_status()
        content = response.json().get("message", {}).get("content", "{}")
        return json.loads(content)
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to Ollama. Is it running?"}
    except json.JSONDecodeError as e:
        return {"error": f"Invalid JSON from LLM: {e}"}
    except Exception as e:
        return {"error": str(e)}


def call_llm_explain_result(user_query: str, result: dict, model: str, tool_name: str) -> str:
    """Call LLM to generate detailed action plan based on tool type.

    Uses local Ollama model for action plan generation.
    """
    # Select appropriate prompt based on tool type
    if tool_name == "generate_isochrone":
        system_prompt = ISOCHRONE_EXPLANATION_PROMPT
    elif tool_name == "find_along_route":
        system_prompt = ALONG_ROUTE_EXPLANATION_PROMPT
    elif tool_name == "multi_step":
        system_prompt = MULTI_STEP_EXPLANATION_PROMPT
    else:
        system_prompt = ROUTE_EXPLANATION_PROMPT

    # Inject today's date into prompt
    today = datetime.now().strftime("%B %d, %Y")
    system_prompt = system_prompt.replace("{date}", today)

    prompt = f'User asked: "{user_query}"\n\nAnalysis result:\n{json.dumps(result, indent=2)}\n\nGenerate the comprehensive report as specified.'

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
            },
            timeout=120,  # Longer timeout for detailed reports
        )
        response.raise_for_status()
        content = response.json().get("message", {}).get("content", "")

        # Validate response - reject if it looks like a tool call or JSON instead of a report
        if not content or content.strip().startswith("[{") or content.strip().startswith('{"'):
            return ""  # Return empty to trigger fallback

        # Basic sanity check - report should have some readable content
        if len(content) < 100:
            return ""

        return content
    except Exception:
        return ""


# =============================================================================
# Display Helpers
# =============================================================================

def render_map(map_data: dict | None, resources_df) -> folium.Map:
    """Render Folium map with routes, isochrones, and markers."""
    m = folium.Map(
        location=[BROWNSVILLE_CENTER["lat"], BROWNSVILLE_CENTER["lon"]],
        zoom_start=14,
        tiles="cartodbpositron"
    )

    # Resource markers - using POI type-specific styling
    if resources_df is not None:
        for _, row in resources_df.iterrows():
            poi_type = row.get("type", "facility")
            style = get_poi_marker_style(poi_type)
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=style["radius"],
                color=style["color"],
                fill=True,
                fillColor=style["fill_color"],
                fillOpacity=0.7,
                popup=f"<b>{row['name']}</b><br>{row['type']}"
            ).add_to(m)

    if not map_data:
        return m

    # Isochrones (render first so routes appear on top)
    if "isochrones" in map_data:
        # Render in reverse order so smaller isochrones appear on top
        for iso in reversed(map_data["isochrones"]):
            if iso.get("polygon_coords"):
                folium.Polygon(
                    locations=iso["polygon_coords"],
                    color=iso.get("color", "#6366f1"),
                    fill=True,
                    fillColor=iso.get("color", "#6366f1"),
                    fillOpacity=0.2,
                    weight=2,
                    tooltip=f"{iso['time_min']} min walking"
                ).add_to(m)

    # Resources within isochrone - using POI type-specific styling
    if "resources_within" in map_data:
        for res in map_data["resources_within"]:
            poi_type = res.get("type", "facility")
            style = get_poi_marker_style(poi_type)
            folium.CircleMarker(
                location=[res["lat"], res["lon"]],
                radius=style["radius"] + 1,  # Slightly larger to stand out
                color=style["color"],
                fill=True,
                fillColor=style["fill_color"],
                fillOpacity=0.9,
                popup=f"<b>{res['name']}</b><br>{res['type']}<br>{res['walking_time_minutes']:.1f} min"
            ).add_to(m)

    # Multiple routes
    if "routes" in map_data:
        for route in map_data["routes"]:
            folium.PolyLine(
                route["coords"],
                weight=5,
                color=route.get("color", "#3b82f6"),
                opacity=0.8,
                tooltip=route.get("label", "Route")
            ).add_to(m)
    # Single route fallback
    elif "route_coords" in map_data:
        folium.PolyLine(
            map_data["route_coords"],
            weight=5,
            color="#3b82f6",
            opacity=0.8
        ).add_to(m)

    # Origin marker
    if "origin" in map_data:
        folium.Marker(
            map_data["origin"],
            popup="Start",
            icon=folium.Icon(color="green", icon="play")
        ).add_to(m)

    # Destination marker
    if "destination" in map_data:
        folium.Marker(
            map_data["destination"],
            popup=f"{map_data.get('dest_name', 'Destination')}<br>{map_data.get('distance', 0):.0f}m",
            icon=folium.Icon(color="red", icon="flag")
        ).add_to(m)

    # Waypoints for multi-step queries (intermediate stops)
    if "waypoints" in map_data:
        waypoint_colors = ["blue", "purple", "orange", "darkred", "cadetblue"]
        for i, wp in enumerate(map_data["waypoints"]):
            if wp.get("is_final"):
                continue  # Skip final destination, it's already rendered above
            coords = wp.get("coords")
            if coords:
                color = waypoint_colors[i % len(waypoint_colors)]
                folium.Marker(
                    coords,
                    popup=f"<b>Step {wp.get('step', i+1)}</b><br>{wp.get('name', 'Waypoint')}",
                    icon=folium.Icon(color=color, icon="info-sign")
                ).add_to(m)

    # Geocoded location
    if "geocoded_location" in map_data:
        geo = map_data["geocoded_location"]
        folium.CircleMarker(
            [geo["lat"], geo["lon"]],
            radius=8,
            color="#fbbf24",
            fill=True,
            fillColor="#fbbf24",
            fillOpacity=0.9,
            popup=f"📍 {geo['name']}"
        ).add_to(m)

    # POIs along route (rendered last so they appear on top of routes and other markers)
    # Uses POI type-specific styling for visual differentiation
    if "pois_along_route" in map_data:
        for poi in map_data["pois_along_route"]:
            poi_type = poi.get("type", "facility")
            style = get_poi_marker_style(poi_type)
            folium.CircleMarker(
                location=[poi["lat"], poi["lon"]],
                radius=style["radius"] + 2,  # Larger to stand out along route
                color=style["color"],
                fill=True,
                fillColor=style["fill_color"],
                fillOpacity=0.9,
                weight=2,
                popup=f"<b>{poi['name']}</b><br>{poi['type']}<br>{poi['distance_from_route_m']:.0f}m from route"
            ).add_to(m)

    return m


def format_route_metrics(metrics: dict) -> str:
    """Format route metrics as a string."""
    if not metrics:
        return ""
    emoji = {"flat": "🟢", "moderate": "🟡", "hilly": "🔴"}.get(metrics.get("difficulty", ""), "⚪")
    parts = [
        f"{emoji} **{metrics.get('difficulty', 'unknown').title()}** terrain",
        f"↗️ +{metrics.get('elevation_gain_m', 0)}m / ↘️ -{metrics.get('elevation_loss_m', 0)}m"
    ]
    if metrics.get("max_grade_pct", 0) > 0:
        parts.append(f"⛰️ Max grade: {metrics['max_grade_pct']:.1f}%")
    return " · ".join(parts)


def format_climate_metrics(climate: dict) -> str:
    """Format climate risk metrics as a string.

    Note: Risk values are normalized indices (0.0-1.0 scale), NOT percentages.
    - flood_risk: FEMA flood zone risk (0=none, 1=high risk zone)
    - heat_risk: Heat Vulnerability Index (0=low, 1=high vulnerability)
    - air_quality_risk: Air quality risk index (0=good, 1=poor)
    """
    if not climate:
        return ""

    # Determine overall risk level
    avg_risk = climate.get("avg_climate_risk", 0)
    if avg_risk < 0.2:
        risk_level = "Low"
        emoji = "🟢"
    elif avg_risk < 0.4:
        risk_level = "Moderate"
        emoji = "🟡"
    elif avg_risk < 0.6:
        risk_level = "Elevated"
        emoji = "🟠"
    else:
        risk_level = "High"
        emoji = "🔴"

    parts = [f"{emoji} **{risk_level} climate risk**"]

    # Add flood info if significant
    flood_risk = climate.get("avg_flood_risk", 0)
    if flood_risk > 0.1:
        flood_exposure = climate.get("flood_exposure_m", 0)
        if flood_exposure > 0:
            parts.append(f"🌊 {flood_exposure:.0f}m flood-prone")
        else:
            # Show as index value, not percentage
            flood_label = "Low" if flood_risk < 0.3 else "Moderate" if flood_risk < 0.6 else "High"
            parts.append(f"🌊 Flood: {flood_label}")

    # Add heat info if significant (HVI index, not percentage)
    heat_risk = climate.get("avg_heat_risk", 0)
    if heat_risk > 0.2:
        # Convert to HVI-style label (1-5 scale commonly used)
        hvi_approx = 1 + heat_risk * 4  # Maps 0-1 to 1-5
        parts.append(f"🌡️ HVI: {hvi_approx:.1f}/5")

    # Add air quality info if significant
    air_quality_risk = climate.get("avg_air_quality_risk", 0)
    if air_quality_risk > 0.2:
        # Show as qualitative label
        aqi_label = "Good" if air_quality_risk < 0.3 else "Moderate" if air_quality_risk < 0.6 else "Poor"
        parts.append(f"💨 Air: {aqi_label}")

    # Add tree coverage if available
    tree_coverage = climate.get("avg_tree_coverage", 0)
    if tree_coverage > 0:
        shade_label = "Low" if tree_coverage < 0.3 else "Moderate" if tree_coverage < 0.6 else "Good"
        parts.append(f"🌳 Shade: {shade_label}")

    return " · ".join(parts)


def format_result(tool_name: str, result: dict) -> str:
    """Format tool result for chat display."""
    if "error" in result:
        return f"❌ {result['error']}"

    if tool_name == "find_nearest":
        if result.get("found"):
            lines = [
                f"✅ **{result['name']}** ({result['type']})",
                f"📍 {result['distance_meters']:.0f}m away · 🚶 {result['walking_time_minutes']:.1f} min walk"
            ]
            if "route_metrics" in result:
                lines.append(format_route_metrics(result["route_metrics"]))
            if "climate_metrics" in result:
                lines.append(format_climate_metrics(result["climate_metrics"]))
            return "\n".join(lines)
        return f"No {result.get('resource_type', 'resources')} found nearby"

    if tool_name == "list_resources":
        count = result.get("total_count", 0)
        lines = [f"Found **{count}** resources:"]
        for r in result.get("resources", [])[:5]:
            lines.append(f"• {r['name']} ({r['type']})")
        if count > 5:
            lines.append(f"_...and {count - 5} more_")
        return "\n".join(lines)

    if tool_name == "calculate_route":
        alternatives = result.get("alternatives", [])
        climate_aware = result.get("climate_aware", False)

        if len(alternatives) > 1:
            colors = {"shortest": "🔵", "flattest": "🟢", "balanced": "🟠", "safest": "🌿"}
            lines = ["**Route Options:**\n"]
            for alt in alternatives:
                indicator = colors.get(alt["name"], "⚪")
                check = " ✓" if alt["name"] == result.get("recommended") else ""
                metrics = alt.get("route_metrics", {})

                # Build the line with basic info
                line = (
                    f"{indicator} **{alt['label']}**{check}: "
                    f"{alt['distance_meters']:.0f}m · {alt['walking_time_minutes']:.1f} min"
                )

                # Add elevation info
                if metrics.get('elevation_gain_m', 0) > 0:
                    line += f" · +{metrics['elevation_gain_m']}m climb"

                # Add climate risk info for each alternative if available
                if "climate_metrics" in alt:
                    climate = alt["climate_metrics"]
                    risk = climate.get("avg_climate_risk", 0)
                    if risk < 0.2:
                        line += " · 🟢 Low risk"
                    elif risk < 0.4:
                        line += " · 🟡 Mod risk"
                    elif risk < 0.6:
                        line += " · 🟠 Elevated"
                    else:
                        line += " · 🔴 High risk"

                lines.append(line)

            if climate_aware:
                lines.append("\n_Climate-aware routing enabled. Recommended route (✓) minimizes flood & heat exposure._")
            else:
                lines.append("\n_Recommended route shown with ✓_")
            return "\n".join(lines)
        else:
            lines = [f"📏 {result['distance_meters']:.0f}m · 🚶 {result['walking_time_minutes']:.1f} min walk"]
            if "route_metrics" in result:
                lines.append(format_route_metrics(result["route_metrics"]))
            if "climate_metrics" in result:
                lines.append(format_climate_metrics(result["climate_metrics"]))
            return "\n".join(lines)

    if tool_name == "generate_isochrone":
        isochrones = result.get("isochrones", [])
        resources = result.get("resources_within", [])
        lines = ["**🗺️ Reachable Area Analysis**\n"]

        for iso in isochrones:
            emoji = {"5": "🟢", "10": "🟡", "15": "🟠", "20": "🔴"}.get(str(iso["time_min"]), "⚪")
            lines.append(f"{emoji} **{iso['time_min']} min**: {iso['node_count']} intersections reachable")

        if resources:
            lines.append(f"\n**📍 {len(resources)} resources within reach:**")
            for r in resources[:8]:
                lines.append(f"• {r['name']} ({r['type']}) - {r['walking_time_minutes']:.1f} min")
            if len(resources) > 8:
                lines.append(f"_...and {len(resources) - 8} more_")

        return "\n".join(lines)

    if tool_name == "find_along_route":
        pois = result.get("pois_found", [])
        buffer = result.get("buffer_meters", 100)

        if not pois:
            return f"No resources found within {buffer}m of the route"

        lines = [f"**🛤️ Found {len(pois)} resources along the route** (within {buffer}m)\n"]

        # Group by type
        by_type = {}
        for poi in pois:
            t = poi["type"]
            if t not in by_type:
                by_type[t] = []
            by_type[t].append(poi)

        for resource_type, items in by_type.items():
            lines.append(f"**{resource_type}** ({len(items)}):")
            for item in items[:3]:
                lines.append(f"  • {item['name']} ({item['distance_from_route_m']}m from route)")
            if len(items) > 3:
                lines.append(f"  _...and {len(items) - 3} more_")

        return "\n".join(lines)

    return json.dumps(result, indent=2)


# =============================================================================
# Main App - Two Column Layout
# =============================================================================

# Additional session state for action plan output
if "action_plan" not in st.session_state:
    st.session_state.action_plan = None


def main():
    engine = st.session_state.engine

    # Load engine and warmup LLM on first run
    if not engine.is_loaded:
        with st.spinner("Loading network data..."):
            engine.load()

    # Warmup LLM in background
    # Note: Embedding model loads lazily on first query to speed up startup
    with st.spinner("Warming up LLM..."):
        llm_ready = warmup_llm(get_current_model())

    # --- Header ---
    st.title("🚨 Emergency Routing Assistant")
    st.caption("Climate-aware emergency services for Brownsville, Brooklyn")

    # --- Sidebar with example queries ---
    with st.sidebar:
        st.header("📊 Status")

        if engine.is_loaded:
            st.success("✓ Network loaded")
            st.caption(f"{engine.resource_count} resources · {engine.node_count:,} nodes")
        else:
            st.error("Failed to load network")

        if llm_ready:
            st.success("✓ LLM ready")
        else:
            st.warning("⚠ LLM not available (check Ollama)")

        # Model selection dropdown
        st.divider()
        st.markdown("### Model Selection")
        selected = st.selectbox(
            "LLM Model",
            options=list(AVAILABLE_MODELS.keys()),
            index=list(AVAILABLE_MODELS.keys()).index(st.session_state.selected_model),
            help="Qwen 2.5 3B is faster, xLAM 8B is more accurate for function calling"
        )
        if selected != st.session_state.selected_model:
            st.session_state.selected_model = selected
            st.rerun()

        st.divider()
        if st.button("🗑️ Clear All", use_container_width=True):
            st.session_state.messages = []
            st.session_state.map_data = None
            st.session_state.action_plan = None
            st.rerun()

        st.divider()
        st.markdown("### Example Queries")

        st.markdown("**🚒 CERT / Emergency:**")
        for ex in CERT_EXAMPLES:
            if st.button(ex, key=f"cert_{ex[:20]}", use_container_width=True):
                st.session_state.pending_query = ex
                st.rerun()

        st.markdown("**🏥 Healthcare:**")
        for ex in HEALTHCARE_EXAMPLES:
            if st.button(ex, key=f"health_{ex[:20]}", use_container_width=True):
                st.session_state.pending_query = ex
                st.rerun()

        st.markdown("**🏠 Resident:**")
        for ex in RESIDENT_EXAMPLES:
            if st.button(ex, key=f"resident_{ex[:20]}", use_container_width=True):
                st.session_state.pending_query = ex
                st.rerun()

        st.markdown("**📋 Multi-step:**")
        for ex in MULTI_STEP_EXAMPLES:
            if st.button(ex, key=f"multi_{ex[:20]}", use_container_width=True):
                st.session_state.pending_query = ex
                st.rerun()

        st.markdown("**🌡️ Climate-Safe:**")
        for ex in CLIMATE_EXAMPLES:
            if st.button(ex, key=f"climate_{ex[:20]}", use_container_width=True):
                st.session_state.pending_query = ex
                st.rerun()

    # ==========================================================================
    # TWO-COLUMN LAYOUT: Chat (left) | Map (right)
    # ==========================================================================
    col_chat, col_map = st.columns([1, 1], gap="medium")

    # --- LEFT COLUMN: Chat Input & History ---
    with col_chat:
        st.subheader("💬 Query")

        # Chat input at the top
        pending = st.session_state.pop("pending_query", None)
        prompt = st.chat_input("Ask about emergency services...") or pending

        # Processing indicator placeholder (appears in chat column)
        processing_placeholder = st.empty()

        # Chat history
        chat_container = st.container(height=350)
        with chat_container:
            if not st.session_state.messages:
                st.info("Enter a query above or select an example from the sidebar.")
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

    # --- RIGHT COLUMN: Map ---
    with col_map:
        st.subheader("🗺️ Map")
        m = render_map(st.session_state.map_data, engine.resources_df)
        st_folium(m, width=None, height=400, returned_objects=[])

    # ==========================================================================
    # ACTION PLAN OUTPUT - Below the two columns
    # ==========================================================================
    st.divider()
    st.subheader("📋 Action Plan Report")

    action_plan_container = st.container()
    with action_plan_container:
        if st.session_state.action_plan:
            st.markdown(st.session_state.action_plan)
        else:
            st.info("Action plan will appear here after you submit a query.")

    # ==========================================================================
    # QUERY PROCESSING (uses placeholder in chat column for spinner)
    # ==========================================================================
    if prompt:
        if not engine.is_loaded:
            st.error("Network not loaded")
            st.stop()

        st.session_state.messages.append({"role": "user", "content": prompt})

        # Helper to show thinking status
        def show_status(message: str):
            processing_placeholder.info(f"🤔 {message}")

        # Geocode locations
        show_status("Recognizing locations...")
        modified_query, geocoded = engine.geocode_query(prompt)

        # Check if this is a multi-step query
        if is_multi_step_query(prompt):
            show_status("Planning multi-step query...")
            plan = call_llm_planner(modified_query)

            if plan.get("multi_step") and plan.get("steps"):
                steps = plan.get("steps", [])
                for i, step in enumerate(steps, 1):
                    show_status(f"Executing step {i}/{len(steps)}: {step.get('description', 'Processing')}...")

                all_results, all_map_data = execute_multi_step_plan(plan, engine)

                # Merge map data from all steps
                merged_map_data = merge_multi_step_map_data(all_map_data)
                if geocoded:
                    merged_map_data["geocoded_location"] = list(geocoded.values())[0]
                st.session_state.map_data = merged_map_data

                # Format chat response (brief summary)
                chat_parts = []
                if geocoded:
                    geo_text = ", ".join([f"📍 {k} ({v['lat']:.4f}, {v['lon']:.4f})" for k, v in geocoded.items()])
                    chat_parts.append(f"_Geocoded: {geo_text}_")
                chat_parts.append(format_multi_step_results(all_results))

                chat_response = "\n\n".join(chat_parts)
                st.session_state.messages.append({"role": "assistant", "content": chat_response})

                # Generate action plan for separate display (code-based, no LLM needed)
                show_status("Generating action plan report...")
                st.session_state.action_plan = generate_multi_step_action_plan(all_results, prompt)

                processing_placeholder.empty()
                st.rerun()

        # Single-step query (default flow)
        show_status("Selecting appropriate tool...")
        # Pass original prompt for embedding selection (before geocoding replaces location names)
        tool_call = call_llm_tool_selection(modified_query, get_current_model(), original_query=prompt)

        if "error" in tool_call:
            chat_response = f"❌ {tool_call['error']}"
            st.session_state.action_plan = None
            st.session_state.messages.append({"role": "assistant", "content": chat_response})
            processing_placeholder.empty()
            st.rerun()

        tool_name = tool_call.get("name", "")
        tool_args = tool_call.get("arguments", {})

        # Show what we're doing
        tool_labels = {
            "find_nearest": "Finding nearest resource...",
            "list_resources": "Listing resources...",
            "calculate_route": "Computing climate-safe route...",
            "generate_isochrone": "Calculating reachable area...",
            "find_along_route": "Finding resources along route...",
        }
        show_status(tool_labels.get(tool_name, "Executing query..."))

        # Execute
        result, map_data = execute_tool(tool_name, tool_args, engine)

        # Update map
        if map_data:
            if geocoded:
                map_data["geocoded_location"] = list(geocoded.values())[0]
            st.session_state.map_data = map_data

        # Format chat response (brief summary)
        chat_parts = []
        if geocoded:
            geo_text = ", ".join([f"📍 {k} ({v['lat']:.4f}, {v['lon']:.4f})" for k, v in geocoded.items()])
            chat_parts.append(f"_Geocoded: {geo_text}_")
        chat_parts.append(format_result(tool_name, result))
        chat_response = "\n\n".join(chat_parts)

        # Store result and display immediately
        st.session_state.messages.append({"role": "assistant", "content": chat_response})

        # Generate action plan for separate display (show status while generating)
        if tool_name in ("find_nearest", "calculate_route", "generate_isochrone", "find_along_route") and "error" not in result:
            # Show placeholder while generating
            show_status("📋 Generating action plan report...")

            # Try LLM explanation first (uses local Ollama model)
            explanation = call_llm_explain_result(prompt, result, get_current_model(), tool_name)
            if explanation:
                st.session_state.action_plan = explanation
            else:
                # Fallback: use code-based report generation
                if tool_name in ("find_nearest", "calculate_route"):
                    st.session_state.action_plan = generate_route_action_plan(result, prompt)
                elif tool_name == "generate_isochrone":
                    st.session_state.action_plan = generate_isochrone_report(result, prompt)
                elif tool_name == "find_along_route":
                    st.session_state.action_plan = generate_corridor_report(result, prompt)
        else:
            st.session_state.action_plan = None

        processing_placeholder.empty()
        st.rerun()


if __name__ == "__main__":
    main()

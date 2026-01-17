"""
Configuration File for Emergency Routing Assistant UI
Customize colors, icons, languages, and behavior here
"""

# =============================================================================
# Application Settings
# =============================================================================

APP_CONFIG = {
    "title": "Emergency Routing Assistant",
    "page_icon": "🚨",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
    "theme": {
        "primaryColor": "#ef4444",
        "backgroundColor": "#0f172a",
        "secondaryBackgroundColor": "#1e293b",
        "textColor": "#f1f5f9",
        "font": "Outfit"
    }
}

# =============================================================================
# Map Configuration
# =============================================================================

MAP_CONFIG = {
    "default_zoom": 14,
    "min_zoom": 10,
    "max_zoom": 18,
    "default_style": "light",  # Options: light, dark, street, satellite
    "show_scale": True,
    "show_fullscreen_button": True,
    "cluster_resources": False,  # Set to True to cluster nearby markers
    "cluster_distance": 50,  # pixels
}

# Center point for Brownsville, Brooklyn
BROWNSVILLE_CENTER = {
    "lat": 40.6694,
    "lon": -73.9125,
    "name": "Brownsville, Brooklyn"
}

# =============================================================================
# Feature Flags
# =============================================================================

FEATURES = {
    "voice_recording": True,
    "media_upload": True,
    "multi_language": True,
    "emergency_banner": True,
    "route_alternatives": True,
    "isochrone_analysis": True,
    "resources_along_route": True,
    "real_time_updates": False,  # Future feature
    "offline_mode": False,  # Future feature
    "push_notifications": False,  # Future feature
}

# =============================================================================
# UI Behavior Settings
# =============================================================================

UI_SETTINGS = {
    "auto_dismiss_banner": False,  # Auto-dismiss emergency banner after X seconds
    "banner_dismiss_timeout": 10,  # seconds
    "animation_speed": "normal",  # Options: slow, normal, fast, none
    "show_coordinates": True,  # Show lat/lon in geocoding results
    "max_chat_messages": 100,  # Maximum chat history to keep
    "default_language": "en",
    "map_height": 500,  # pixels
    "enable_dark_mode": True,
}

# =============================================================================
# Resource Display Settings
# =============================================================================

RESOURCE_DISPLAY = {
    "show_all_on_load": True,  # Show all resources when page loads
    "max_results_display": 10,  # Maximum results to show in list
    "highlight_nearest": True,  # Highlight nearest resource
    "show_walking_time": True,
    "show_distance": True,
    "group_by_category": True,
}

# =============================================================================
# Route Calculation Settings
# =============================================================================

ROUTE_SETTINGS = {
    "default_profile": "foot-walking",  # walking profile
    "calculate_alternatives": True,
    "max_alternatives": 3,
    "prefer_flat_routes": True,  # For accessibility
    "avoid_stairs": False,  # Future feature
    "max_route_distance": 10000,  # meters (10km max)
}

# =============================================================================
# Isochrone Settings
# =============================================================================

ISOCHRONE_SETTINGS = {
    "default_time_limits": [5, 10, 15],  # minutes
    "max_time_limit": 30,  # minutes
    "show_resources_within": True,
    "resource_limit": 50,  # max resources to show
}

# =============================================================================
# Media Upload Settings
# =============================================================================

MEDIA_SETTINGS = {
    "max_file_size": 10 * 1024 * 1024,  # 10MB
    "allowed_image_types": ["jpg", "jpeg", "png", "gif"],
    "allowed_video_types": ["mp4", "mov", "avi", "webm"],
    "save_to_disk": False,  # Save uploaded files to disk
    "upload_directory": "./uploads",
}

# =============================================================================
# Voice Recording Settings
# =============================================================================

VOICE_SETTINGS = {
    "max_recording_duration": 300,  # seconds (5 minutes)
    "audio_format": "wav",
    "sample_rate": 44100,
    "save_recordings": False,
    "recording_directory": "./recordings",
}

# =============================================================================
# Notification Settings
# =============================================================================

NOTIFICATION_SETTINGS = {
    "enable_success_messages": True,
    "enable_error_messages": True,
    "enable_info_messages": True,
    "auto_clear_messages": True,
    "message_duration": 3,  # seconds
}

# =============================================================================
# Emergency Response Settings
# =============================================================================

EMERGENCY_SETTINGS = {
    "priority_resources": ["hospital", "fire_station", "police"],
    "emergency_phone": "911",
    "show_emergency_contacts": True,
    "emergency_contacts": {
        "Police": "911",
        "Fire": "911",
        "Medical": "911",
        "NYC Emergency Management": "311",
        "Poison Control": "1-800-222-1222",
    }
}

# =============================================================================
# Cooling Center Specific Settings
# =============================================================================

COOLING_CENTER_SETTINGS = {
    "show_capacity": False,  # Future feature
    "show_hours": False,  # Future feature
    "highlight_24h_centers": True,
    "show_amenities": False,  # AC, water, restrooms, etc.
    "temperature_threshold": 90,  # °F - show special alerts above this
}

# =============================================================================
# Accessibility Settings
# =============================================================================

ACCESSIBILITY_SETTINGS = {
    "high_contrast_mode": False,
    "large_text_mode": False,
    "screen_reader_support": True,
    "keyboard_navigation": True,
    "color_blind_friendly": True,
}

# =============================================================================
# Advanced Settings
# =============================================================================

ADVANCED_SETTINGS = {
    "debug_mode": False,
    "log_user_queries": False,
    "cache_geocoding_results": True,
    "cache_duration": 3600,  # seconds (1 hour)
    "enable_analytics": False,
    "api_timeout": 30,  # seconds
}

# =============================================================================
# Customization Examples
# =============================================================================

"""
EXAMPLE CUSTOMIZATIONS:

1. Change to dark theme:
   APP_CONFIG["theme"]["primaryColor"] = "#3b82f6"
   APP_CONFIG["theme"]["backgroundColor"] = "#000000"
   UI_SETTINGS["enable_dark_mode"] = True

2. Enable clustering for dense areas:
   MAP_CONFIG["cluster_resources"] = True
   MAP_CONFIG["cluster_distance"] = 100

3. Focus on cooling centers:
   COOLING_CENTER_SETTINGS["show_capacity"] = True
   COOLING_CENTER_SETTINGS["show_hours"] = True
   EMERGENCY_SETTINGS["priority_resources"] = ["cooling_center", "hospital"]

4. Mobile-optimized settings:
   UI_SETTINGS["map_height"] = 400
   MAP_CONFIG["default_zoom"] = 13
   RESOURCE_DISPLAY["max_results_display"] = 5

5. Accessibility mode:
   ACCESSIBILITY_SETTINGS["high_contrast_mode"] = True
   ACCESSIBILITY_SETTINGS["large_text_mode"] = True
   ROUTE_SETTINGS["prefer_flat_routes"] = True
   ROUTE_SETTINGS["avoid_stairs"] = True

6. Emergency mode (fast response):
   UI_SETTINGS["animation_speed"] = "none"
   RESOURCE_DISPLAY["show_all_on_load"] = False
   MAP_CONFIG["default_zoom"] = 15
   NOTIFICATION_SETTINGS["auto_clear_messages"] = True
"""

# =============================================================================
# Validation
# =============================================================================

def validate_config():
    """Validate configuration settings and return any errors."""
    errors = []
    
    # Validate map zoom levels
    if MAP_CONFIG["default_zoom"] < MAP_CONFIG["min_zoom"]:
        errors.append("default_zoom must be >= min_zoom")
    if MAP_CONFIG["default_zoom"] > MAP_CONFIG["max_zoom"]:
        errors.append("default_zoom must be <= max_zoom")
    
    # Validate time limits
    if ISOCHRONE_SETTINGS["max_time_limit"] > 60:
        errors.append("max_time_limit should not exceed 60 minutes")
    
    # Validate file sizes
    if MEDIA_SETTINGS["max_file_size"] > 50 * 1024 * 1024:
        errors.append("max_file_size should not exceed 50MB")
    
    # Validate recording duration
    if VOICE_SETTINGS["max_recording_duration"] > 600:
        errors.append("max_recording_duration should not exceed 10 minutes")
    
    return errors


def get_active_features():
    """Return list of enabled features."""
    return [feature for feature, enabled in FEATURES.items() if enabled]


def print_config_summary():
    """Print a summary of current configuration."""
    print("=" * 60)
    print("EMERGENCY ROUTING ASSISTANT - CONFIGURATION SUMMARY")
    print("=" * 60)
    print(f"\nApp Title: {APP_CONFIG['title']}")
    print(f"Default Language: {UI_SETTINGS['default_language']}")
    print(f"Map Style: {MAP_CONFIG['default_style']}")
    print(f"\nActive Features ({len(get_active_features())} enabled):")
    for feature in get_active_features():
        print(f"  ✓ {feature}")
    
    errors = validate_config()
    if errors:
        print(f"\n⚠️  Configuration Errors ({len(errors)}):")
        for error in errors:
            print(f"  ❌ {error}")
    else:
        print("\n✅ Configuration is valid")
    print("=" * 60)


if __name__ == "__main__":
    print_config_summary()

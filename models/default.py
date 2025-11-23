mesh_default_values = dict(
    RADIUS="62.5",
    RADIUS_CORE="4.1",
    LC_CORE="1.5",
    LC_CLADDING="1.5",
    LC_SHELL="1.5",
    LC_CORE_OUT="1.5",
    LC_CLADDING_OUT="1.5",
    LC_SHELL_OUT="1.5",
    LC_TAPERING_MIDDLE="1",
    LC_INTERSECTION="1",
    HORIZONTAL_PML="10",
    PML_THICKNESS="20",
    LC_PML_CORE="1.5",
    LC_PML_CLAD="1.5",
    LC_PML_BORDER="1.5",
    LC_CONTROL_POINTS="25",
    PROFILE="",
    POWER="1",
)

fem_default_values = dict(
    n_core = "1.45173",
    n_clad =  "1.44602",
    n_coat = "1.400",
    wavelength = "1.555",
    absorption_left = "1.0",
    absorption_right = "1.0",
    absorption_updown = "1.0",
)

fem_series_default_values = dict(
    n_core = "1.45173",
    n_clad =  "1.44602",
    n_coat = "1.400",
    wavelength_start = "1.450",
    wavelength_end = "1.600",
    steps = "5",
    absorption_left = "1.0",
    absorption_right = "1.0",
    absorption_updown = "1.0",
)
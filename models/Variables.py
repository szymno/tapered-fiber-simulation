from enum import Enum


class Variables:
    __LCSingle = dict(
        RADIUS = "RADIUS",
        RADIUS_CORE = "RADIUS_CORE",
        LC_CORE = "LC_CORE",
        LC_CLADDING = "LC_CLADDING",
        LC_SHELL = "LC_SHELL",
        LC_CORE_OUT = "LC_CORE_OUT",
        LC_CLADDING_OUT = "LC_CLADDING_OUT",
        LC_SHELL_OUT = "LC_SHELL_OUT",
        LC_TAPERING_MIDDLE = "LC_TAPERING_MIDDLE",
        LC_INTERSECTION = "LC_INTERSECTION",
        HORIZONTAL_PML = "HORIZONTAL_PML",
        PML_THICKNESS = "PML_THICKNESS",
        LC_PML_CORE = "LC_PML_CORE",
        LC_PML_CLAD = "LC_PML_CLAD",
        LC_PML_BORDER = "LC_PML_BORDER",
        LC_CONTROL_POINTS = "LC_CONTROL_POINTS",
        POWER = "POWER",
    )


    __FEM = dict(
        n_core="n_core",
        n_clad="n_clad",
        n_coat="n_coat",
        wavelength="wavelength",
        absorption_left="absorption_left",
        absorption_right="absorption_right",
        absorption_updown="absorption_updown"
    )

    __FEM_Series = dict(
        n_core="n_core",
        n_clad="n_clad",
        n_coat="n_coat",
        absorption_left="absorption_left",
        absorption_right="absorption_right",
        absorption_updown="absorption_updown",
        wavelength_start="wavelength_start",
        wavelength_end="wavelength_end",
        steps="steps",
    )

    @staticmethod
    def enum_from_dicts(enum_name: str, *field_dicts: dict[str, str]):
        members = dict()
        for field in field_dicts:
            members.update(field)

        return Enum(enum_name, members)

    Single: Enum = enum_from_dicts("Single", __LCSingle)
    FEM: Enum = enum_from_dicts("FEM", __FEM)
    FEM_Series: Enum = enum_from_dicts("FEM_Series", __FEM_Series)
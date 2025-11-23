import gmsh
import numpy as np
from time import perf_counter
from typing import List, Tuple, Optional

import matplotlib.pyplot as plt
import matplotlib.tri as mtri


import time
from functools import wraps


from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


def timeit(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"Function '{func.__name__}' executed in {end_time - start_time:.6f} seconds")
        return result
    return wrapper


class Arg:
    LENGTH = "LENGTH"
    RADIUS = "RADIUS"
    RADIUS_CORE = "RADIUS_CORE"
    CLAD_PERCENT = "CLAD_PERCENT"
    CORE_PERCENT = "CORE_PERCENT"
    LC_CORE = "LC_CORE"
    LC_CLADDING = "LC_CLADDING"
    LC_SHELL = "LC_SHELL"
    LC_CORE_OUT = "LC_CORE_OUT"
    LC_CLADDING_OUT = "LC_CLADDING_OUT"
    LC_SHELL_OUT = "LC_SHELL_OUT"
    LC_TAPERING_MIDDLE = "LC_TAPERING_MIDDLE"
    LC_INTERSECTION = "LC_INTERSECTION"
    HORIZONTAL_PML = "HORIZONTAL_PML"
    PML_THICKNESS = "PML_THICKNESS"
    LC_PML_CORE = "LC_PML_CORE"
    LC_PML_CLAD = "LC_PML_CLAD"
    LC_PML_BORDER = "LC_PML_BORDER"
    PART_INDEX = "PART_INDEX"
    PART_COUNT = "PART_COUNT"
    LC_CONTROL_POINTS = "LC_CONTROL_POINTS"
    PROFILE = "PROFILE"
    POWER = "POWER"
    CLAD_TAPERINGS = "CLAD_TAPERINGS"
    CORE_TAPERINGS = "CORE_TAPERINGS"


class GmshMesh:
    points: np.ndarray
    simplices: np.ndarray

    indices_triangle_core: np.ndarray
    indices_triangle_cladding: np.ndarray
    indices_triangle_coating: np.ndarray
    indices_triangle_lower_PML: np.ndarray
    indices_triangle_upper_PML: np.ndarray
    indices_triangle_right_PML: np.ndarray
    indices_triangle_left_PML: np.ndarray

    indices_point_input: list[int]
    indices_point_core_input: list[int]
    indices_point_output: list[int]
    indices_point_core_output: list[int]
    indices_point_boundary: list[int]

    def __init__(self, **kwargs) -> None:
        self.LENGTH = kwargs[Arg.LENGTH]
        self.RADIUS = kwargs[Arg.RADIUS]
        self.RADIUS_CORE = kwargs[Arg.RADIUS_CORE]

        self.LC_CORE = kwargs[Arg.LC_CORE]
        self.LC_CLADDING = kwargs[Arg.LC_CLADDING]
        self.LC_SHELL = kwargs[Arg.LC_SHELL]

        self.LC_CORE_OUT = kwargs[Arg.LC_CORE_OUT]
        self.LC_CLADDING_OUT = kwargs[Arg.LC_CLADDING_OUT]
        self.LC_SHELL_OUT = kwargs[Arg.LC_SHELL_OUT]

        self.LC_TAPERING_MIDDLE = kwargs[Arg.LC_TAPERING_MIDDLE]
        self.LC_INTERSECTION = kwargs[Arg.LC_INTERSECTION]

        self.HORIZONTAL_PML = kwargs[Arg.HORIZONTAL_PML]
        self.PML_THICKNESS = kwargs[Arg.PML_THICKNESS]
        self.LC_PML_CORE = kwargs[Arg.LC_PML_CORE]
        self.LC_PML_CLAD = kwargs[Arg.LC_PML_CLAD]
        self.LC_PML_BORDER = kwargs[Arg.LC_PML_BORDER]

        self.PART_INDEX = kwargs.get(Arg.PART_INDEX, 0)
        self.PART_COUNT = kwargs.get(Arg.PART_COUNT, 1)

        self.LC_CONTROL_POINTS = kwargs[Arg.LC_CONTROL_POINTS]
        self.PROFILE = kwargs.get(Arg.PROFILE, "sinusoidal")
        self.POWER = kwargs[Arg.POWER]

        self.CLAD_TAPERINGS = kwargs[Arg.CLAD_TAPERINGS]
        self.CORE_TAPERINGS = kwargs[Arg.CORE_TAPERINGS]

    def add_3pt_spline(self, y0: float, y1: float, y2: float, lc0: float, lc1: float, lc2: float) -> Tuple[int, List[int]]:
        x0, x1, x2 = 0.0, self.LENGTH / 2.0, self.LENGTH
        p0 = gmsh.model.occ.addPoint(x0, y0, 0.0, lc0)
        p1 = gmsh.model.occ.addPoint(x1, y1, 0.0, lc1)
        p2 = gmsh.model.occ.addPoint(x2, y2, 0.0, lc2)
        spline = gmsh.model.occ.addSpline([p0, p1, p2])
        return spline, [p0, p1, p2]


    def add_multi_taper_spline(self, radius_start: float, taperings: List[dict],
                            lc_start: float, lc_mid: float, lc_end: Optional[float] = None,
                            n_internal: int = 20, profile: str = "quadratic", power: int = 1
                            ) -> Tuple[int, List[int]]:
        pts: List[int] = []

        def taper_scale(f: float, pct: float, profile: str = "sinusoidal", power: int = 1) -> float:
            if profile == "linear":
                return 1 - pct * f
            elif profile == "quadratic":
                return 1 - pct * (4.0 * f * (1.0 - f))
            elif profile == "cubic":
                return 1 - pct * (1 - (2*f - 1)**4)
            elif profile == "sinusoidal":
                return 1 - pct * (np.sin(np.pi * f) ** power)
            else:
                raise ValueError(f"unknown profile: {profile}")

        x = 0.0
        p0 = gmsh.model.occ.addPoint(0.0, float(radius_start), 0.0, float(lc_start))
        pts.append(p0)

        if lc_end is None:
            lc_end = lc_mid

        for seg in taperings:
            L = float(seg["length"])
            pct = float(seg["percent"])

            for i in range(1, n_internal + 1):
                frac = i / (n_internal + 1)
                xi = x + frac * L

                y_scale = taper_scale(frac, pct, profile, power)
                yi = float(radius_start) * y_scale
                p_mid = gmsh.model.occ.addPoint(xi, yi, 0.0, float(lc_mid))
                pts.append(p_mid)

            x += L
            p_end = gmsh.model.occ.addPoint(x, float(radius_start), 0.0, float(lc_end))
            pts.append(p_end)

        global_spline = gmsh.model.occ.addSpline(pts)

        return int(global_spline), pts

    def mirror_entities(self, entity_list: List[Tuple[int, int]], mirror_plane=(0, 1, 0, 0)) -> List[Tuple[int, int]]:
        copies = gmsh.model.occ.copy(entity_list)
        gmsh.model.occ.mirror(copies, *mirror_plane)
        return copies


    def make_curve_loop_surface(self, curve_tags: List[int]) -> int:
        loop = gmsh.model.occ.addCurveLoop(curve_tags)
        surf = gmsh.model.occ.addPlaneSurface([loop])
        return surf

    def create_cladding_core_surfaces(self):
        spline_clad, pts_clad = self.add_multi_taper_spline(
            radius_start=self.RADIUS,
            taperings=self.CLAD_TAPERINGS,
            lc_start=self.LC_CLADDING,
            lc_mid=self.LC_TAPERING_MIDDLE,
            lc_end=self.LC_CLADDING_OUT,
            n_internal=self.LC_CONTROL_POINTS,
            profile=self.PROFILE,
            power=self.POWER
        )

        spline_core, pts_core = self.add_multi_taper_spline(
            radius_start=self.RADIUS_CORE,
            taperings=self.CORE_TAPERINGS,
            lc_start=self.LC_CORE,
            lc_mid=self.LC_TAPERING_MIDDLE,
            lc_end=self.LC_CORE_OUT,
            n_internal=self.LC_CONTROL_POINTS,
            profile=self.PROFILE,
            power=self.POWER
        )

        v_end = gmsh.model.occ.addSpline([pts_clad[-1], pts_core[-1]])
        v_start = gmsh.model.occ.addSpline([pts_clad[0], pts_core[0]])

        surface_main = self.make_curve_loop_surface([spline_clad, v_end, -spline_core, -v_start])

        to_copy = [(1, spline_clad), (1, spline_core), (1, v_end), (1, v_start)]
        mirror_copies = self.mirror_entities(to_copy)

        surface_mirror = self.make_curve_loop_surface([
            mirror_copies[0][1],
            mirror_copies[2][1],
            -mirror_copies[1][1],
            -mirror_copies[3][1]
        ])

        core_left_pt = gmsh.model.occ.addPoint(0.0, 0.0, 0.0, self.LC_CORE)
        core_right_pt = gmsh.model.occ.addPoint(self.LENGTH, 0.0, 0.0, self.LC_CORE_OUT)
        core_left_line = gmsh.model.occ.addSpline([pts_core[0], core_left_pt])
        core_right_line = gmsh.model.occ.addSpline([pts_core[-1], core_right_pt])

        core_copy_list = [(1, core_left_line), (1, core_right_line)]
        core_mirror_copies = gmsh.model.occ.copy(core_copy_list)
        gmsh.model.occ.mirror(core_mirror_copies, 0, 1, 0, 0)

        core_surface = self.make_curve_loop_surface([
            -core_left_line, spline_core, core_right_line,
            -core_mirror_copies[1][1], -mirror_copies[1][1], core_mirror_copies[0][1]
        ])

        return (surface_main, surface_mirror, core_surface,
                spline_clad, spline_core, pts_clad, pts_core,
                mirror_copies, core_mirror_copies)

    def create_top_bottom_shells(self, spline_clad_tag: int, pts_clad: List[int], mirror_copies):
        p_start, p_end = pts_clad[0], pts_clad[-1]

        top_y = self.RADIUS + self.HORIZONTAL_PML
        pt_top_left = gmsh.model.occ.addPoint(0.0, top_y, 0.0, self.LC_SHELL)
        pt_top_middle = gmsh.model.occ.addPoint(self.LENGTH / 2.0, top_y, 0.0, self.LC_SHELL)
        pt_top_right = gmsh.model.occ.addPoint(self.LENGTH, top_y, 0.0, self.LC_SHELL_OUT)

        spline_top = gmsh.model.occ.addSpline([pt_top_left, pt_top_middle, pt_top_right])
        vline_left_top = gmsh.model.occ.addLine(pt_top_left, p_start)
        vline_right_top = gmsh.model.occ.addLine(p_end, pt_top_right)

        loop_top_curves = [spline_top, -vline_right_top, -spline_clad_tag, -vline_left_top]
        surface_top = self.make_curve_loop_surface(loop_top_curves)

        mirror_top = gmsh.model.occ.copy([(1, spline_top), (1, vline_left_top), (1, vline_right_top)])
        gmsh.model.occ.mirror(mirror_top, 0, 1, 0, 0)

        loop_bottom = gmsh.model.occ.addCurveLoop([
            mirror_top[0][1], mirror_top[2][1], mirror_copies[0][1], mirror_top[1][1]
        ])
        surface_bottom = gmsh.model.occ.addPlaneSurface([loop_bottom])

        return surface_top, surface_bottom, spline_top, mirror_top


    def compute_rectangle_trim(self) -> Tuple[int, float]:
        ymin, ymax = -(self.RADIUS + self.HORIZONTAL_PML), (self.RADIUS + self.HORIZONTAL_PML)
        xpart = self.LENGTH / float(self.PART_COUNT)
        rect_tag = gmsh.model.occ.addRectangle(self.PART_INDEX * xpart, ymin, 0.0, xpart, ymax - ymin)
        return rect_tag, xpart


    def intersect_and_sync(self, surface_tags: List[int], rect_tag: int):
        to_intersect = [(2, s) for s in surface_tags]
        inter = gmsh.model.occ.intersect(to_intersect, [(2, rect_tag)], removeObject=True, removeTool=True)
        gmsh.model.occ.synchronize()
        return inter


    def classify_boundary_points_from_intersections(self, intersections, x_split: float):
        left_tags, right_tags = [], []
        left_coords, right_coords = [], []
        layer_values = set()

        if not intersections or len(intersections) < 2:
            return left_tags, left_coords, right_tags, right_coords, layer_values

        for e in intersections[1]:
            for entry in e:
                dim = entry[0]; tag = entry[1]
                if dim != 2:
                    continue
                boundary = gmsh.model.getBoundary([(dim, tag)], oriented=False, recursive=True)
                for bdim, btag in boundary:
                    if bdim != 0:
                        continue
                    if btag in left_tags or btag in right_tags:
                        continue
                    x, y, _ = gmsh.model.getValue(0, btag, [])
                    if np.isclose(x, x_split):
                        side_tags, side_coords = left_tags, left_coords
                    else:
                        side_tags, side_coords = right_tags, right_coords
                    for i, yc in enumerate(side_coords):
                        if y <= yc:
                            side_coords.insert(i, y)
                            side_tags.insert(i, btag)
                            break
                    else:
                        side_coords.append(y)
                        side_tags.append(btag)

                _, y_min, _, _, y_max, _ = gmsh.model.occ.getBoundingBox(dim, tag)
                layer_values.add(max(abs(y_min), abs(y_max)))

        return left_tags, left_coords, right_tags, right_coords, layer_values


    def unique_sorted_layers_desc(self, layer_values: set) -> List[float]:
        return sorted({round(v, 6) for v in layer_values}, reverse=True)


    def assign_mesh_sizes_on_boundary(self, intersections, layers_sorted_desc: List[float], xpart: float):
        if not intersections or len(intersections) < 2:
            return
        for e in intersections[1]:
            for entry in e:
                dim, tag = entry[0], entry[1]
                if dim != 2:
                    continue
                boundary = gmsh.model.getBoundary([(dim, tag)], oriented=False, recursive=True)
                for bdim, btag in boundary:
                    if bdim != 0:
                        continue
                    x, y, _ = gmsh.model.getValue(0, btag, [])
                    if np.isclose(self.PART_INDEX * xpart, x):
                        size_set = [self.LC_CORE, self.LC_CLADDING, self.LC_SHELL][::-1]
                    else:
                        size_set = [self.LC_CORE_OUT, self.LC_CLADDING_OUT, self.LC_SHELL_OUT][::-1]
                    
                    for i, layer_val in enumerate(layers_sorted_desc):
                        if np.abs(y) <= layer_val or np.isclose(y, layer_val):
                            gmsh.model.mesh.setSize([(0, btag)], float(size_set[i]))


    def add_pml_zone(self, side_point_tags: List[int], side_point_coords: List[float],
                    x_shift: float, name_group: str, layers_sorted_desc: List[float], xpart: float) -> Tuple[List[int], List[int]]:
        if not side_point_tags:
            return [], []

        pml_pts = []
        for pt_tag in side_point_tags:
            x_pt, y_pt, _ = gmsh.model.getValue(0, pt_tag, [])
            size_set = [self.LC_PML_CORE, self.LC_PML_CLAD, self.LC_PML_BORDER][::-1] if np.isclose(self.PART_INDEX * xpart, x_pt) else [self.LC_PML_CORE, self.LC_PML_CLAD, self.LC_PML_BORDER][::-1]
            lc_value = size_set[-1]
            for i, layer_val in enumerate(layers_sorted_desc):
                if np.abs(y_pt) <= layer_val or np.isclose(y_pt, layer_val):
                    lc_value = size_set[i]
            pml_pts.append(gmsh.model.occ.addPoint(x_pt + x_shift, y_pt, 0.0, float(lc_value)))

        horiz_lines = [gmsh.model.occ.addLine(pt, pml_pt) for pt, pml_pt in zip(side_point_tags, pml_pts)]
        vert_lines = [gmsh.model.occ.addLine(p0, p1) for p0, p1 in zip(pml_pts[1:], pml_pts[:-1])]

        vert_old = []
        for i in range(len(side_point_tags) - 1):
            a_pt = side_point_tags[i]
            b_pt = side_point_tags[i + 1]
            found = None
            for ad in gmsh.model.getAdjacencies(0, a_pt)[0]:
                try:
                    a_b = gmsh.model.getBoundary([(1, ad)], oriented=True)
                except Exception:
                    continue
                end_tags = {a_b[0][1], a_b[1][1]}
                if end_tags == {a_pt, b_pt}:
                    found = ad
                    break
            if found is None:
                for ad in gmsh.model.getAdjacencies(0, b_pt)[0]:
                    try:
                        a_b = gmsh.model.getBoundary([(1, ad)], oriented=True)
                    except Exception:
                        continue
                    end_tags = {a_b[0][1], a_b[1][1]}
                    if end_tags == {a_pt, b_pt}:
                        found = ad
                        break
            if found is None:
                for ad in gmsh.model.getAdjacencies(0, a_pt)[0]:
                    try:
                        a_b = gmsh.model.getBoundary([(1, ad)], oriented=True)
                    except Exception:
                        continue
                    end_tags = {a_b[0][1], a_b[1][1]}
                    if end_tags.issubset(set(side_point_tags)):
                        found = ad
                        break
            if found is None:
                raise RuntimeError(f"Could not find interior connecting line between points {a_pt} and {b_pt}.")
            vert_old.append(found)

        surface_tags = []
        for i in range(len(horiz_lines) - 1):
            loop_curves = [horiz_lines[i], vert_old[i], horiz_lines[i + 1], vert_lines[i]]
            try:
                loop = gmsh.model.occ.addCurveLoop(loop_curves)
                s = gmsh.model.occ.addPlaneSurface([loop])
            except Exception as e:
                raise RuntimeError(f"failed to make PML loop with curves {loop_curves}: {e}")
            surface_tags.append(s)

        gmsh.model.occ.synchronize()
        pg = gmsh.model.addPhysicalGroup(2, surface_tags) if surface_tags else -1
        if pg != -1:
            gmsh.model.setPhysicalName(2, pg, name_group)

        border_lines = vert_lines + ([horiz_lines[0]] if horiz_lines else []) + ([horiz_lines[-1]] if horiz_lines else [])
        return surface_tags, border_lines


    def create_boundary_line_groups(self, left_pts: List[int], right_pts: List[int]):
        def collect_interior_lines(side_point_tags: List[int]) -> List[int]:
            lines_col = []
            for pt in side_point_tags:
                adj = gmsh.model.getAdjacencies(0, pt)[0]
                for ad in adj:
                    a, b = gmsh.model.getBoundary([(1, ad)], oriented=True)
                    if a[1] in side_point_tags and b[1] in side_point_tags and ad not in lines_col:
                        lines_col.append(ad)
            return lines_col

        left_interior_lines = collect_interior_lines(left_pts)
        right_interior_lines = collect_interior_lines(right_pts)

        if left_interior_lines:
            pg_core_input = gmsh.model.addPhysicalGroup(1, left_interior_lines[2:-2]) if len(left_interior_lines) > 4 else -1
            if pg_core_input != -1:
                gmsh.model.setPhysicalName(1, pg_core_input, "core_input")
            pg_input = gmsh.model.addPhysicalGroup(1, left_interior_lines)
            gmsh.model.setPhysicalName(1, pg_input, "input")
        else:
            left_interior_lines = []

        if right_interior_lines:
            pg_core_output = gmsh.model.addPhysicalGroup(1, right_interior_lines[2:-2]) if len(right_interior_lines) > 4 else -1
            if pg_core_output != -1:
                gmsh.model.setPhysicalName(1, pg_core_output, "core_output")
            pg_output = gmsh.model.addPhysicalGroup(1, right_interior_lines)
            gmsh.model.setPhysicalName(1, pg_output, "output")
        else:
            right_interior_lines = []

        return left_interior_lines, right_interior_lines


    def finalize_and_generate_mesh(self, run_gui: bool):
        gmsh.model.occ.synchronize()
        gmsh.model.occ.remove_all_duplicates()
        gmsh.model.occ.remove(gmsh.model.occ.getEntities(dim=1), recursive=True)
        gmsh.model.occ.remove(gmsh.model.occ.getEntities(dim=0), recursive=True)
        gmsh.model.occ.synchronize()

        gmsh.option.setNumber("General.NumThreads", 6)
        gmsh.model.mesh.generate(2)

        if run_gui:
            gmsh.fltk.run()

    @timeit
    def extract_mesh_data(self):
        data = {"points": None, "lines": [], "triangles": [], "physicals": {}}

        nodeTags, coords, _ = gmsh.model.mesh.getNodes()
        nodesStart = min(nodeTags)
        points = np.array(coords).reshape(-1, 3)[:, :2]
        data["points"] = points

        _, elemTags1, elemNodeTags1 = gmsh.model.mesh.getElements(dim=1)
        linesStart = min(elemTags1[0])
        lines_array = (np.array(elemNodeTags1[0]).reshape(-1, 2) - nodesStart)
        data["lines"] = lines_array.tolist()

        _, elemTags2, elemNodeTags2 = gmsh.model.mesh.getElements(dim=2)
        trianglesStart = min(elemTags2[0])
        triangles_array = (np.array(elemNodeTags2[0]).reshape(-1, 3) - nodesStart)

        seen = set()
        triangles_list = []
        for tri in triangles_array:
            tri_tuple = tuple(tri)
            if tri_tuple not in seen:
                seen.add(tri_tuple)
                triangles_list.append(list(tri))
        data["triangles"] = triangles_list

        for dim in [1, 2]:
            for dimPhys, tagPhys in gmsh.model.getPhysicalGroups(dim=dim):
                name = gmsh.model.getPhysicalName(dimPhys, tagPhys)
                data["physicals"][name] = {"lines": [], "triangles": [], "nodes": []}
                entities = gmsh.model.getEntitiesForPhysicalGroup(dim, tagPhys)
                node_set = set()
                elem_list = []

                for entity in entities:
                    _, elemTags, elemNodeTags = gmsh.model.mesh.getElements(dim, entity)
                    elems = np.array(elemNodeTags[0]).reshape(-1, dim+1) - nodesStart
                    if dim == 1:
                        elem_list.extend(elemTags[0] - linesStart)
                    else:
                        elem_list.extend(elemTags[0] - trianglesStart)
                    node_set.update(elems.flatten())

                if dim == 1:
                    data["physicals"][name]["lines"] = elem_list
                else:
                    data["physicals"][name]["triangles"] = elem_list
                data["physicals"][name]["nodes"] = list(node_set)

        return data

    def main(self, run_gui: bool = True):
        t_start = perf_counter()
        gmsh.initialize()
        gmsh.model.add("tapered_spline_OCC_fixed_full")

        (surface_main, surface_mirror, core_surface,
        spline_clad, spline_core, pts_clad, pts_core,
        mirror_copies, core_mirror_copies) = self.create_cladding_core_surfaces()

        surface_top, surface_bottom, spline_top, mirror_top = self.create_top_bottom_shells(spline_clad, pts_clad, mirror_copies)

        rect_tag, xpart = self.compute_rectangle_trim()
        gmsh.model.occ.synchronize()

        surfaces_for_intersect = [surface_main, surface_mirror, core_surface, surface_top, surface_bottom]
        intersections = self.intersect_and_sync(surfaces_for_intersect, rect_tag)

        x_split = self.PART_INDEX * xpart
        left_tags, left_coords, right_tags, right_coords, layer_values = self.classify_boundary_points_from_intersections(
            intersections, x_split=x_split
        )
        layers_sorted_desc = self.unique_sorted_layers_desc(layer_values)

        self.assign_mesh_sizes_on_boundary(intersections, layers_sorted_desc, xpart)

        tags_pml_left, border_left = self.add_pml_zone(left_tags, left_coords, -self.PML_THICKNESS, "left_PML", layers_sorted_desc, xpart)
        tags_pml_right, border_right = self.add_pml_zone(right_tags, right_coords, self.PML_THICKNESS, "right_PML", layers_sorted_desc, xpart)

        interior_left_lines, interior_right_lines = self.create_boundary_line_groups(left_tags, right_tags)

        tag_bnd_down, tag_bnd_up = None, None
        if left_tags:
            candidates = gmsh.model.getAdjacencies(0, left_tags[0])[0]
            for candidate in candidates:
                a, b = gmsh.model.getBoundary([(1, candidate)], oriented=True)
                if a[1] in (left_tags[0], right_tags[0] if right_tags else None) and b[1] in (left_tags[0], right_tags[0] if right_tags else None):
                    tag_bnd_down = candidate
                    break
        if left_tags:
            candidates = gmsh.model.getAdjacencies(0, left_tags[-1])[0]
            for candidate in candidates:
                a, b = gmsh.model.getBoundary([(1, candidate)], oriented=True)
                if a[1] in (left_tags[-1], right_tags[-1] if right_tags else None) and b[1] in (left_tags[-1], right_tags[-1] if right_tags else None):
                    tag_bnd_up = candidate
                    break

        layers_surfaces: List[List[int]] = [[], [], []]
        if intersections and len(intersections) > 0:
            for ent in intersections[0]:
                dim, tag = ent[0], ent[1]
                if dim != 2:
                    continue
                _, ymin, _, _, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
                y_val = max(abs(ymin), abs(ymax))
                for i, val in enumerate(reversed(layers_sorted_desc)):
                    if np.abs(y_val) <= val or np.isclose(y_val, val):
                        layers_surfaces[i].append(int(tag))
                        break

        core_group_surfaces = layers_surfaces[0] + (tags_pml_left[2:-2] if len(tags_pml_left) > 2 else []) + (tags_pml_right[2:-2] if len(tags_pml_right) > 2 else [])
        cladding_group_surfaces = layers_surfaces[1] + ([tags_pml_left[1], tags_pml_left[-2]] if len(tags_pml_left) > 2 else []) + ([tags_pml_right[1], tags_pml_right[-2]] if len(tags_pml_right) > 2 else [])
        coating_group_surfaces = layers_surfaces[2] + ([tags_pml_left[0], tags_pml_left[-1]] if len(tags_pml_left) > 0 else []) + ([tags_pml_right[0], tags_pml_right[-1]] if len(tags_pml_right) > 0 else [])

        boundary_line_tags = border_left + border_right
        if tag_bnd_down:
            boundary_line_tags.append(tag_bnd_down)
        if tag_bnd_up:
            boundary_line_tags.append(tag_bnd_up)

        if boundary_line_tags:
            boundary_line_tags = list(set(boundary_line_tags))
            pg_boundary = gmsh.model.addPhysicalGroup(1, boundary_line_tags)
            gmsh.model.setPhysicalName(1, pg_boundary, "boundary")

        if core_group_surfaces:
            core_group_surfaces = list(set(core_group_surfaces))
            pg_core = gmsh.model.addPhysicalGroup(2, core_group_surfaces)
            gmsh.model.setPhysicalName(2, pg_core, "core")
        if cladding_group_surfaces:
            cladding_group_surfaces = list(set(cladding_group_surfaces))
            pg_cladding = gmsh.model.addPhysicalGroup(2, cladding_group_surfaces)
            gmsh.model.setPhysicalName(2, pg_cladding, "cladding")
        if coating_group_surfaces:
            coating_group_surfaces = list(set(coating_group_surfaces))
            pg_coating = gmsh.model.addPhysicalGroup(2, coating_group_surfaces)
            gmsh.model.setPhysicalName(2, pg_coating, "coating")

        t_end = perf_counter()
        print("TIME ELAPSED:", t_end - t_start)

        self.finalize_and_generate_mesh(run_gui)
        
        mesh = self.extract_mesh_data()

        self.points = np.array(mesh["points"])[:, :2]
        self.simplices = np.array(mesh["triangles"])

        self.indices_triangle_core = mesh["physicals"]["core"]["triangles"]
        self.indices_triangle_cladding = mesh["physicals"]["cladding"]["triangles"]
        self.indices_triangle_coating = mesh["physicals"]["coating"]["triangles"]
        self.indices_triangle_right_PML = mesh["physicals"]["right_PML"]["triangles"]
        self.indices_triangle_left_PML = mesh["physicals"]["left_PML"]["triangles"]

        self.indices_point_input = mesh["physicals"]["input"]["nodes"]
        self.indices_point_core_input = mesh["physicals"]["core_input"]["nodes"]
        self.indices_point_output = mesh["physicals"]["output"]["nodes"]
        self.indices_point_core_output = mesh["physicals"]["core_output"]["nodes"]
        self.indices_point_boundary = mesh["physicals"]["boundary"]["nodes"]

        gmsh.finalize()
    
        

    def plot_mesh_regions(self, figsize=(6, 6)):
        triang = mtri.Triangulation(self.points[:, 0], self.points[:, 1], self.simplices)

        regions = {
            "core": self.indices_triangle_core,
            "cladding": self.indices_triangle_cladding,
            "coating": self.indices_triangle_coating,
            "right_PML": self.indices_triangle_right_PML,
            "left_PML": self.indices_triangle_left_PML,
        }

        for region, indices in regions.items():
            if len(indices) == 0:
                continue
            fig, ax = plt.subplots(figsize=figsize)
            mask = np.zeros(len(self.simplices), dtype=bool)
            mask[indices] = True
            ax.tripcolor(triang, facecolors=mask, cmap="coolwarm",
                        alpha=0.7, edgecolors="k", linewidth=0.3)
            ax.set_title(f"Region: {region}")
            ax.set_aspect("equal")
            plt.show()

        point_sets = {
            "input": self.indices_point_input,
            "core_input": self.indices_point_core_input,
            "output": self.indices_point_output,
            "core_output": self.indices_point_core_output,
            "boundary": self.indices_point_boundary,
        }

        markers = {
            "input": ("o", "blue"),
            "core_input": ("o", "red"),
            "output": ("s", "blue"),
            "core_output": ("s", "red"),
            "boundary": ("x", "black"),
        }

        for name, indices in point_sets.items():
            if len(indices) == 0:
                continue
            fig, ax = plt.subplots(figsize=figsize)
            ax.triplot(triang, lw=0.2, color="gray", alpha=0.5)
            x = self.points[indices, 0]
            y = self.points[indices, 1]
            marker, color = markers[name]
            ax.scatter(x, y, marker=marker, color=color, label=name, zorder=5)
            ax.set_title(f"Points: {name}")
            ax.legend()
            ax.set_aspect("equal")
            plt.show()

    @staticmethod
    def tri_areas(points, tris):
        a = points[tris[:,0]]; b = points[tris[:,1]]; c = points[tris[:,2]]
        return 0.5 * ((b[:,0]-a[:,0])*(c[:,1]-a[:,1]) - (b[:,1]-a[:,1])*(c[:,0]-a[:,0]))

    @timeit
    def test_post(self): #  TODO zmienić nazwę
        areas = self.tri_areas(self.points, self.simplices)
        neg = np.where(areas < 0)[0]
        if neg.size:
            s = self.simplices
            s[neg, 1], s[neg, 2] = s[neg, 2].copy(), s[neg, 1].copy()


if __name__ == "__main__":
    kwargs = kwargs = {
        Arg.RADIUS: 50.0,
        Arg.RADIUS_CORE: 9.0,
        Arg.CLAD_PERCENT: 0.0,
        Arg.CORE_PERCENT: 0.0,

        Arg.LC_CORE: 1.0,
        Arg.LC_CLADDING: 1.5,
        Arg.LC_SHELL: 2.0,

        Arg.LC_CORE_OUT: 2.0,
        Arg.LC_CLADDING_OUT: 2.5,
        Arg.LC_SHELL_OUT: 3.0,

        Arg.LC_TAPERING_MIDDLE: 0.8,
        Arg.LC_INTERSECTION: 1.0,

        Arg.HORIZONTAL_PML: 10.0,
        Arg.PML_THICKNESS: 10.0,
        Arg.LC_PML_CORE: 1.5,
        Arg.LC_PML_CLAD: 1.5,
        Arg.LC_PML_BORDER: 1.5,

        Arg.PART_INDEX: 0,
        Arg.PART_COUNT: 1,
        Arg.LC_CONTROL_POINTS: 5,
        Arg.PROFILE: "sinusoidal",
        Arg.POWER: 2,

        Arg.CLAD_TAPERINGS: [
            {"length": 100.0, "percent": 0},
            {"length": 100.0, "percent": 0.5},
            {"length": 100.0, "percent": 0},
            {"length": 100.0, "percent": 0.5},
            # {"length": 1000.0, "percent": 1},
        ],
        Arg.CORE_TAPERINGS: [
            {"length": 100.0, "percent": 0},
            {"length": 100.0, "percent": 0.5},
            {"length": 100.0, "percent": 0},
            {"length": 100.0, "percent": 0.5},
            # {"length": 1000.0, "percent": 1},
        ],
    }

    length = 0
    for i in kwargs[Arg.CORE_TAPERINGS]:
        length += i["length"]

    kwargs.update({Arg.LENGTH: length})

    mesh = GmshMesh(**kwargs)
    mesh.main(run_gui=True)
    mesh.test_post()
    print(len(mesh.points), len(mesh.simplices))
    
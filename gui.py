
import multiprocessing
import tkinter as t
from tkinter import messagebox

import numpy as np

from matplotlib import pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk # type: ignore


from gmsh_mesh import GmshMesh as Mesh
from fem import FEM, TransmissionResult


from models.default import mesh_default_values, fem_default_values, fem_series_default_values
from models.const import SINGLE_TAPERING, DOUBLE_TAPERING
from models.Variables import Variables
from models.LabelEntry import LabelEntry
from models.VarHolder import VarHolder

from helpers.create_label_entry import create_label_entry


def check_variables(enum, variables: dict) -> bool:
    for name in enum:
        if name.value not in variables.keys():
            print(name.value)
            messagebox.showwarning("Warning", "Variables not set")
            return True
    return False


def read_variables(variables: dict[str, int | float | str], entries: dict[str, LabelEntry], special: tuple[str] = tuple()) -> bool:
    variables.clear()
    ok = True

    for entry in entries.values():
        var: str = entry.variable.get().replace(",", ".")
        try:
            varFloat = float(var)
            if entry.name in special:
                variables[entry.name] = int(varFloat)
                continue
                # if not 0 < varFloat <= 1:
                #     entry.variable.set("must be 0 < x <= 1")
                #     ok = False
                #     continue
            elif varFloat <= 0:
                entry.variable.set("must be > 0")
                ok = False
                continue
            variables[entry.name] = varFloat
        except ValueError:
            entry.variable.set("not a float")
            ok = False

    return ok


def create_mesh(mesh_var: VarHolder, entries_tapers: list[LabelEntry], variables: dict[str, float|int], entries: dict[str, LabelEntry]):
    print(variables)
    ok = read_variables(variables, entries, ("LC_CONTROL_POINTS",)) # type: ignore
    if not ok:
        messagebox.showwarning("Warning", "Variables not OK")
        return
    
    length = 0 
    tapers = []
    for length_i in range(0, len(entries_tapers) - 1, 2):
        taper_i = length_i + 1

        length += float(entries_tapers[length_i].variable.get().replace(",", "."))
        tapers.append({"length": float(entries_tapers[length_i].variable.get().replace(",", ".")), "percent": float(entries_tapers[taper_i].variable.get().replace(",", "."))})

    variables.update({
        "LENGTH": length,
        "CLAD_TAPERINGS": tapers,
        "CORE_TAPERINGS": tapers,
    }) # type: ignore

    if check_variables(Variables.Single, variables):
        return


    print(variables)
    mesh = Mesh(**variables)
    mesh.main(False)
    mesh.test_post()

    mesh_var.set(mesh)


def show_transmission_plot(frame: t.Frame, fem_var: VarHolder) -> bool:
    fem: FEM = fem_var.get()
    if fem is None:
        messagebox.showwarning("Warning", "FEM not set")
        return False

    fig, axes = fem.get_transmission_plot()
    axes.set_xlabel("Fiber diameter [µm]")
    axes.set_ylabel("Normalized field amplitude")
    fig.tight_layout()
    canvas = FigureCanvasTkAgg(fig, master = frame)   
    canvas.draw() 
  
    toolbar = NavigationToolbar2Tk(canvas, frame) 
    toolbar.update() 
  
    canvas.get_tk_widget().pack(fill=t.BOTH, expand=t.TRUE)

    
    return True

def show_fem_plot(frame: t.Frame, fem_var: VarHolder) -> bool:
    fem: FEM = fem_var.get()
    if fem is None:
        messagebox.showwarning("Warning", "FEM not set")
        return False

    fig, axes = fem.plot_finished()
    
    axes.set_xlabel("Fiber length [µm]")
    axes.set_ylabel("Fiber diameter [µm]")
    fig.tight_layout()
    canvas = FigureCanvasTkAgg(fig, master = frame)   
    canvas.draw() 
  
    toolbar = NavigationToolbar2Tk(canvas, frame) 
    toolbar.update() 
  
    canvas.get_tk_widget().pack(fill=t.BOTH, expand=t.TRUE)
    return True


def show_mesh_plot(frame: t.Frame, mesh_var: VarHolder):
    mesh: Mesh = mesh_var.get()
    if mesh is None:
        messagebox.showwarning("Warning", "Mesh not set")
        return False

    fig, axes = plt.subplots(1, 1)
    points = mesh.points
    simplices = mesh.simplices

    axes.set_title(f"Mesh - {len(simplices)} elements, {len(points)} nodes")
    axes.axis("equal")
    axes.set_xlabel("Fiber length [µm]")
    axes.set_ylabel("Fiber diameter [µm]")
    axes.triplot(points[:, 0], points[:, 1], simplices[mesh.indices_triangle_coating], color='g', label="Coating")
    axes.triplot(points[:, 0], points[:, 1], simplices[mesh.indices_triangle_cladding], color='r', label="Cladding")
    axes.triplot(points[:, 0], points[:, 1], simplices[mesh.indices_triangle_core], color='b', label="Core")
    
    fig.legend(loc="upper right", bbox_to_anchor=(1, 1), borderaxespad=0.5)
    fig.tight_layout()

    canvas = FigureCanvasTkAgg(fig, master = frame)   
    canvas.draw() 
  
  
    toolbar = NavigationToolbar2Tk(canvas, frame) 
    toolbar.update() 
  
    canvas.get_tk_widget().pack(fill=t.BOTH, expand=t.TRUE)
    return True


def show_transmission_series_plot(frame: t.Frame, series_list_var: VarHolder, variables: dict[str, float | int]) -> bool:
    transmission_list: list[TransmissionResult] = series_list_var.get()
    if not transmission_list:
        messagebox.showwarning("Warning", "No transmission data to plot")
        return False

    try:
        wavelength_start = variables["wavelength_start"]
        wavelength_end = variables["wavelength_end"]
        steps = variables["steps"]
    except KeyError as e:
        messagebox.showwarning("Warning", f"Missing variable for plotting: {e}")
        return False

    wavelengths = np.linspace(wavelength_start, wavelength_end, int(steps), endpoint=True)
    trapz_values = [tr.transmission_trapz for tr in transmission_list]
    simps_values = [tr.transmission_simps for tr in transmission_list]
    print(trapz_values)
    print(wavelengths)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(wavelengths, trapz_values, label="Trapezoidal", marker="o")
    ax.plot(wavelengths, simps_values, label="Simpson", marker="x")
    ax.set_xlabel("Wavelength (μm)")
    ax.set_ylabel("Transmission (%)")
    ax.set_title("Transmission / Wavelength")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    plt.show()

    return True


def add_taper_fields(frame, number, variables, entries_tapers: list[LabelEntry]):
    length = create_label_entry(frame, f"LENGTH_{number}", variables)
    taper  = create_label_entry(frame, f"TAPER_{number}",  variables)
    entries_tapers.extend([length, taper])

def remove_taper_fields(frame, entries_tapers: list[LabelEntry]):
    if len(entries_tapers) < 2:
        return
    
    taper = entries_tapers.pop()
    length = entries_tapers.pop()

    taper.frame_entry.destroy()
    length.frame_entry.destroy()

def show_config_mesh(frame: t.Frame, mesh_var: VarHolder, variables: dict[str, float | int]):
    if len(variables) == 0:
        variables.update(mesh_default_values) # type: ignore

    canvas = t.Canvas(frame, bg="yellow", highlightthickness=0)
    scrollbar = t.Scrollbar(frame, orient="vertical", command=canvas.yview)
    scroll_frame = t.Frame(canvas, bg="yellow")

    scroll_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")
        )
    )

    canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

    canvas.configure(yscrollcommand=scrollbar.set)
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    frame_typename = t.Frame(scroll_frame, bg="yellow")
    label_typename = t.Label(frame_typename, justify="center", text="MESH", bg="yellow")
    label_typename.pack(fill="x")
    frame_typename.pack(fill="x", pady=2)

    frame_entries = t.Frame(scroll_frame, bg="yellow")
    frame_entries.pack(fill="x", pady=2)

    entries: dict[str, LabelEntry] = {}
    for val in Variables.Single: # type: ignore
        entry = create_label_entry(frame_entries, val.value, variables)
        entries[entry.name] = entry

    entries_tapers: list[LabelEntry] = []
    buttons_entries = t.Frame(scroll_frame, bg="yellow")
    buttons_entries.pack(fill="x", pady=2)

    button_add_taper = t.Button(
        buttons_entries,
        text="ADD TAPER",
        command=lambda: add_taper_fields(frame_entries, len(entries_tapers) // 2 + 1, variables, entries_tapers),
        bg="red"
    )
    button_del_taper = t.Button(
        buttons_entries,
        text="REMOVE TAPER",
        command=lambda: remove_taper_fields(frame_entries, entries_tapers),
        bg="red"
    )
    button_read = t.Button(
        buttons_entries,
        text="CREATE MESH",
        command=lambda: create_mesh(mesh_var, entries_tapers, variables, entries),
        bg="red"
    )

    button_add_taper.pack(fill="x", pady=1)
    button_del_taper.pack(fill="x", pady=1)
    button_read.pack(fill="x", pady=1)

    def _on_mousewheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    canvas.bind_all("<MouseWheel>", _on_mousewheel)

def calculate_fem_process_func(queue: multiprocessing.Queue, fem: FEM):
    steps = [
        ("Preparing input distribution...", fem.prepare_input_distribution),
        ("Preparing coefficients...", fem.prepare_coefficients),
        ("Preparing global matrices...", fem.prepare_global_matrices),
        ("Calculating...", fem.calculate),
    ]

    for message, func in steps:
        queue.put(message)
        func()

    queue.put(fem.phi)


def start_fem_subprocess(root: t.Tk, queue: multiprocessing.Queue, fem_var: VarHolder) -> multiprocessing.Process:
    def check_result():
        while not queue.empty():
            item = queue.get()
            if isinstance(item, np.ndarray):
                fem = fem_var.get()
                fem.phi = item
                fem_var.set(fem)
                root.title("FINISHED")
                messagebox.showinfo("FINISHED", "Finished calculating")
                return
            root.title(str(item))
        root.after(300, check_result)

    fem = fem_var.get()
    process = multiprocessing.Process(target=calculate_fem_process_func, args=(queue, fem))
    process.start()
    root.after(300, check_result)
    return process


def start_calculating_fem(root: t.Tk, process_var: VarHolder, fem_var: VarHolder,
                          mesh_var: VarHolder, variables: dict[str, int | float],
                          entries: dict[str, LabelEntry]):

    mesh = mesh_var.get()
    if mesh is None:
        messagebox.showwarning("Warning", "Mesh not set")
        return

    if not read_variables(variables, entries): # type: ignore
        messagebox.showwarning("Warning", "Variables not OK")
        return

    try:
        n_core = variables["n_core"]
        n_clad = variables["n_clad"]
        n_coat = variables["n_coat"]
        # n_0 = np.average((n_core, n_clad))
        wavelength = variables["wavelength"]
        absorption_left = variables["absorption_left"]
        absorption_right = variables["absorption_right"]
        absorption_updown = variables["absorption_updown"]
    except KeyError as e:
        messagebox.showwarning("Warning", f"Missing variable: {e}")
        return

    current_process = process_var.get()
    if current_process and current_process.is_alive():
        messagebox.showwarning("Warning", "Calculation already running")
        return


    ncore, nclad = 100, 93
    n_0 = np.sqrt((ncore * variables.get("n_core") ** 2 + nclad * variables.get("n_clad") ** 2) / (ncore + nclad)) # type: ignore
    fem = FEM(mesh, n_core, n_clad, n_coat, n_0, wavelength, absorption_left, absorption_right, absorption_updown)
    fem_var.set(fem)

    queue = multiprocessing.Queue()
    process = start_fem_subprocess(root, queue, fem_var)
    process_var.set(process)


def show_config_fem(root: t.Tk, frame: t.Frame, process_var: VarHolder,
                    fem_var: VarHolder, mesh_var: VarHolder, variables: dict[str, float | int]):
    if not variables:
        variables.update(fem_default_values) # type: ignore

    frame_typename = t.Frame(frame, bg="yellow")
    label_typename = t.Label(frame_typename, text="FEM", bg="yellow", justify=t.CENTER)
    label_typename.pack(fill=t.BOTH, expand=True)
    frame_typename.pack(side=t.TOP, fill=t.X)

    entries: dict[str, LabelEntry] = {}
    for val in Variables.FEM: # type: ignore
        entry = create_label_entry(frame, val.value, variables)
        entries[entry.name] = entry

    t.Button(
        frame,
        text="START",
        command=lambda: start_calculating_fem(root, process_var, fem_var, mesh_var, variables, entries),
        bg='red'
    ).pack(fill=t.BOTH)


def calculate_fem_process_func_series(queue: multiprocessing.Queue, mesh: Mesh, variables: dict[str, int | float]):
    wavelengths = np.linspace(
        variables["wavelength_start"],
        variables["wavelength_end"],
        int(variables["steps"]),
        endpoint=True
    )

    for i, wavelength in enumerate(wavelengths, 1):
        ncore, nclad = 100, 93
        n_0 = np.sqrt((ncore * variables.get("n_core") ** 2 + nclad * variables.get("n_clad") ** 2) / (ncore + nclad)) # type: ignore
        fem = FEM(
            mesh,
            variables.get("n_core"), # type: ignore
            variables.get("n_clad"), # type: ignore
            variables.get("n_coat"), # type: ignore
            n_0,
            wavelength,
            variables.get("absorption_left"), # type: ignore
            variables.get("absorption_right"), # type: ignore
            variables.get("absorption_updown") # type: ignore
        )

        queue.put(f"Calculating {i}/{len(wavelengths)}")

        for func in [fem.prepare_coefficients, fem.prepare_global_matrices, fem.prepare_input_distribution, fem.calculate]:
            func()

        queue.put(fem.get_transmission())

    queue.put("FINISHED")


def start_fem_subprocess_series(root: t.Tk, queue: multiprocessing.Queue, mesh: Mesh, series_list_var: VarHolder, variables: dict[str, int | float]) -> multiprocessing.Process:
    def check_result():
        while not queue.empty():
            item = queue.get()
            if isinstance(item, TransmissionResult) or isinstance(item, dict):
                current_list = series_list_var.get()
                current_list.append(item)
                series_list_var.set(current_list)
                continue
            elif str(item) == "FINISHED":
                root.title("FINISHED")
                messagebox.showinfo("FINISHED", "Finished calculating")
                return
            root.title(str(item))
        root.after(300, check_result)

    process = multiprocessing.Process(target=calculate_fem_process_func_series, args=(queue, mesh, variables))
    process.start()
    root.after(300, check_result)
    return process


def start_calculating_fem_series(
    root: t.Tk,
    process_var: VarHolder,
    series_list_var: VarHolder,
    mesh_var: VarHolder,
    variables: dict[str, int | float | str],
    entries: dict[str, LabelEntry]
):
    mesh = mesh_var.get()
    if mesh is None:
        messagebox.showwarning("Warning", "Mesh not set")
        return

    if not read_variables(variables, entries):
        messagebox.showwarning("Warning", "Variables not OK")
        return

    required_keys = [
        "n_core", "n_clad", "n_coat", "wavelength_start", "wavelength_end",
        "steps", "absorption_left", "absorption_right", "absorption_updown"
    ]
    for key in required_keys:
        if key not in variables:
            messagebox.showwarning("Warning", f"Missing variable: {key}")
            return

    current_process = process_var.get()
    if current_process and current_process.is_alive():
        messagebox.showwarning("Warning", "Calculation already running")
        return

    queue = multiprocessing.Queue()
    series_list_var.set([])
    process = start_fem_subprocess_series(root, queue, mesh, series_list_var, variables) # type: ignore
    process_var.set(process)


def show_config_fem_series(
    root: t.Tk,
    frame: t.Frame,
    process_var: VarHolder,
    fem_var: VarHolder,
    mesh_var: VarHolder,
    variables: dict[str, float | int | str]
):
    if not variables:
        variables.update(fem_series_default_values)

    frame_typename = t.Frame(frame, bg="yellow")
    label_typename = t.Label(frame_typename, text="FEM SERIES", bg="yellow", justify=t.CENTER)
    label_typename.pack(fill=t.BOTH, expand=True)
    frame_typename.pack(side=t.TOP, fill=t.X)

    entries: dict[str, LabelEntry] = {}
    for val in Variables.FEM_Series: # type: ignore
        entry = create_label_entry(frame, val.value, variables)
        entries[entry.name] = entry

    t.Button(
        frame,
        text="START",
        command=lambda: start_calculating_fem_series(root, process_var, fem_var, mesh_var, variables, entries),
        bg='red'
    ).pack(fill=t.BOTH)


def main():
    main_window = t.Tk()
    main_window.title("TOF Simulator")
    main_window.geometry("1000x800")
    main_window.columnconfigure(1, weight=1)

    menu_bar = t.Menu(main_window)
    main_window.config(menu=menu_bar)

    mesh_config_frame = None
    fem_config_frame = None
    fem_series_config_frame = None

    mesh_plot_frame = None
    fem_plot_frame = None
    transmissions_plot_frame = None

    mesh_config_variables = dict()
    fem_editor_variables = dict()
    fem_series_variables = dict()

    mesh_var = VarHolder(None)
    fem_var = VarHolder(None)
    series_list_var = VarHolder([])

    process_var = VarHolder(None)
    # value_simulation_type = t.StringVar(value=SINGLE_TAPERING)

    def on_close():
        plt.close('all')
        process = process_var.get()
        if process is not None:
            process.kill()
        main_window.destroy()

    main_window.protocol("WM_DELETE_WINDOW", on_close)

    plot_menu = t.Menu(menu_bar, tearoff=0)
    menu_bar.add_cascade(label='Plots', menu=plot_menu)

    def create_close_frame_plot_mesh():
        nonlocal mesh_plot_frame
        if mesh_plot_frame and mesh_plot_frame.winfo_exists():
            mesh_plot_frame.destroy()
            return
        mesh_plot_frame = t.Frame(main_window)
        mesh_plot_frame.pack(side=t.RIGHT, fill=t.BOTH, expand=True)
        if not show_mesh_plot(mesh_plot_frame, mesh_var):
            mesh_plot_frame.destroy()

    def create_close_frame_plot_fem():
        nonlocal fem_plot_frame
        if fem_plot_frame and fem_plot_frame.winfo_exists():
            fem_plot_frame.destroy()
            return
        fem_plot_frame = t.Frame(main_window)
        fem_plot_frame.pack(side=t.RIGHT, fill=t.BOTH, expand=True)
        if not show_fem_plot(fem_plot_frame, fem_var):
            fem_plot_frame.destroy()

    def create_close_frame_plot_transmission():
        nonlocal transmissions_plot_frame
        if transmissions_plot_frame and transmissions_plot_frame.winfo_exists():
            transmissions_plot_frame.destroy()
            return
        transmissions_plot_frame = t.Frame(main_window)
        transmissions_plot_frame.pack(side=t.RIGHT, fill=t.BOTH, expand=True)
        if not show_transmission_plot(transmissions_plot_frame, fem_var):
            transmissions_plot_frame.destroy()
    
    def create_close_frame_plot_transmission_series():
        nonlocal transmissions_plot_frame
        if transmissions_plot_frame and transmissions_plot_frame.winfo_exists():
            transmissions_plot_frame.destroy()
            return
        transmissions_plot_frame = t.Frame(main_window)
        transmissions_plot_frame.pack(side=t.RIGHT, fill=t.BOTH, expand=True)
        if not show_transmission_series_plot(transmissions_plot_frame, series_list_var, fem_series_variables):
            transmissions_plot_frame.destroy()


    plot_menu.add_command(label='Show/Close mesh', command=create_close_frame_plot_mesh)
    plot_menu.add_command(label='Show/Close FEM', command=create_close_frame_plot_fem)
    plot_menu.add_command(label='Show/Close transmission', command=create_close_frame_plot_transmission)
    plot_menu.add_command(label='Show/Close transmission (series)', command=create_close_frame_plot_transmission_series)

    mesh_menu = t.Menu(menu_bar, tearoff=0)
    menu_bar.add_cascade(label='Mesh', menu=mesh_menu)

    def create_frame_config_mesh():
        nonlocal mesh_config_frame
        if mesh_config_frame and mesh_config_frame.winfo_exists():
            mesh_config_frame.destroy()
        mesh_config_frame = t.Frame(main_window, bg='lightblue', bd=3, cursor='hand2', highlightcolor='red', highlightthickness=2, highlightbackground='black')
        show_config_mesh(mesh_config_frame, mesh_var, mesh_config_variables)
        mesh_config_frame.pack(side=t.LEFT, fill=t.Y)

    def reset_mesh_variables():
        mesh_config_variables.clear()
        create_frame_config_mesh()

    mesh_menu.add_command(label='Open editor', command=create_frame_config_mesh)
    mesh_menu.add_command(label='Reset variables', command=reset_mesh_variables)
    mesh_menu.add_command(label='Close editor', command=lambda: mesh_config_frame.destroy() if mesh_config_frame else None)
    mesh_menu.add_command(label='DEBUG', command=lambda: print(mesh_config_variables))
    mesh_menu.add_command(label='DEBUG2', command=lambda: print(mesh_var.get()))

    fem_menu = t.Menu(menu_bar, tearoff=0)
    menu_bar.add_cascade(label='FEM', menu=fem_menu)

    def create_frame_config_fem():
        nonlocal fem_config_frame
        if fem_config_frame and fem_config_frame.winfo_exists():
            fem_config_frame.destroy()
        fem_config_frame = t.Frame(main_window, bg='lightblue', bd=3, cursor='hand2', highlightcolor='red', highlightthickness=2, highlightbackground='black')
        show_config_fem(main_window, fem_config_frame, process_var, fem_var, mesh_var, fem_editor_variables)
        fem_config_frame.pack(side=t.LEFT, fill=t.Y)

    def reset_fem_variables():
        fem_editor_variables.clear()
        create_frame_config_fem()

    fem_menu.add_command(label='Open editor', command=create_frame_config_fem)
    fem_menu.add_command(label='Reset variables', command=reset_fem_variables)
    fem_menu.add_command(label='Close editor', command=lambda: fem_config_frame.destroy() if fem_config_frame else None)
    fem_menu.add_command(label='DEBUG', command=lambda: print(fem_editor_variables))

    def create_frame_config_fem_series():
        nonlocal fem_series_config_frame
        if fem_series_config_frame and fem_series_config_frame.winfo_exists():
            fem_series_config_frame.destroy()
        fem_series_config_frame = t.Frame(main_window, bg='lightblue', bd=3, cursor='hand2', highlightcolor='red', highlightthickness=2, highlightbackground='black')
        show_config_fem_series(main_window, fem_series_config_frame, process_var, series_list_var, mesh_var, fem_series_variables)
        fem_series_config_frame.pack(side=t.LEFT, fill=t.Y)

    def reset_fem_series_variables():
        fem_series_variables.clear()
        create_frame_config_fem_series()

    fem_menu.add_separator()
    fem_menu.add_command(label='Open series config', command=create_frame_config_fem_series)
    fem_menu.add_command(label='Reset series variables', command=reset_fem_series_variables)
    fem_menu.add_command(label='Close series config', command=lambda: fem_series_config_frame.destroy() if fem_series_config_frame else None)
    fem_menu.add_command(label='DEBUG series', command=lambda: print(fem_series_variables))

    return main_window


if __name__ == "__main__":
    multiprocessing.freeze_support()

    main_window = main()

    main_window.mainloop()

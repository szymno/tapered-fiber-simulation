import tkinter as t

from models.LabelEntry import LabelEntry

def create_label_entry(frame: t.Frame, name: str, default_values: dict) -> LabelEntry:
    variable = t.StringVar(frame, default_values.get(name, ""), name)
    frame_entry = t.Frame(frame)
    name_label = t.Label(frame_entry, justify=t.RIGHT, text=name)
    name_entry = t.Entry(frame_entry, textvariable=variable)    
    name_label.pack(fill=t.BOTH, side=t.LEFT, expand=t.TRUE)
    name_entry.pack(fill=t.BOTH, expand=t.TRUE)

    frame_entry.pack(fill=t.X, expand=t.TRUE)
    return LabelEntry(name, name_entry, name_label, variable, frame_entry)

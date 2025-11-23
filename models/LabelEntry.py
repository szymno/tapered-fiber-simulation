import tkinter as t

class LabelEntry:
    def __init__(self, name: str, entry: t.Entry, label: t.Label, variable: t.Variable, frame_entry: t.Frame):
        self.name = name
        self.entry = entry
        self.label = label
        self.variable = variable
        self.frame_entry = frame_entry
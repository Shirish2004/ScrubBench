class Hud:
    def __init__(self, title="ScrubBench"):
        import omni.ui as ui

        self.ui = ui
        self.win = ui.Window(title, width=520, height=210, dockPreference=ui.DockPreference.LEFT_BOTTOM)
        self.labels = {}
        with self.win.frame:
            with ui.VStack(spacing=4):
                for k in ("task", "instruction", "phase", "episode", "stats", "help"):
                    self.labels[k] = ui.Label("", word_wrap=True, height=0)

    def set(self, **kw):
        for k, v in kw.items():
            if k in self.labels:
                self.labels[k].text = str(v)

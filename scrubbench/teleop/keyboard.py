import numpy as np

from scrubbench.utils.se3 import axis_angle, make_T

HELP = ("W/S: +x/-x  A/D: +y/-y  Q/E: up/down  I/K: pitch  J/L: yaw  U/O: roll  "
        "SPACE: toggle gripper  ENTER: finish episode  BACKSPACE: discard  H: home  SHIFT: fine")

LIN = {"W": (0, 1), "S": (0, -1), "A": (1, 1), "D": (1, -1), "Q": (2, 1), "E": (2, -1)}
ANG = {"I": (1, 1), "K": (1, -1), "J": (2, 1), "L": (2, -1), "U": (0, 1), "O": (0, -1)}


class KeyboardTeleop:
    def __init__(self, lin_speed=0.10, ang_speed=0.8, hz=20):
        import carb.input
        import omni.appwindow

        self.ci = carb.input
        self.lin, self.ang, self.dt = lin_speed, ang_speed, 1.0 / hz
        self.pressed = set()
        self.opening = 1.0
        self.flags = {"finish": False, "discard": False, "home": False}
        self._input = carb.input.acquire_input_interface()
        self._kb = omni.appwindow.get_default_app_window().get_keyboard()
        self._sub = self._input.subscribe_to_keyboard_events(self._kb, self._on_key)

    def _on_key(self, e, *_):
        name = e.input.name if hasattr(e.input, "name") else str(e.input)
        name = name.replace("KEY_", "")
        if e.type == self.ci.KeyboardEventType.KEY_PRESS:
            self.pressed.add(name)
            if name == "SPACE":
                self.opening = 0.0 if self.opening > 0.5 else 1.0
            elif name == "ENTER":
                self.flags["finish"] = True
            elif name == "BACKSPACE":
                self.flags["discard"] = True
            elif name == "H":
                self.flags["home"] = True
        elif e.type == self.ci.KeyboardEventType.KEY_RELEASE:
            self.pressed.discard(name)
        return True

    def delta(self):
        scale = 0.3 if ("LEFT_SHIFT" in self.pressed or "RIGHT_SHIFT" in self.pressed) else 1.0
        v = np.zeros(3)
        w = np.zeros(3)
        for k, (i, s) in LIN.items():
            if k in self.pressed:
                v[i] += s
        for k, (i, s) in ANG.items():
            if k in self.pressed:
                w[i] += s
        return v * self.lin * self.dt * scale, w * self.ang * self.dt * scale

    def apply(self, T_base):
        dv, dw = self.delta()
        T = T_base.copy()
        T[:3, 3] += dv
        n = np.linalg.norm(dw)
        if n > 0:
            T[:3, :3] = T[:3, :3] @ axis_angle(dw / n, n)
        return T

    def pop(self, flag):
        v = self.flags[flag]
        self.flags[flag] = False
        return v

    def close(self):
        self._input.unsubscribe_to_keyboard_events(self._kb, self._sub)

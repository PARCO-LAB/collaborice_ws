from raylib import BLACK, DrawText


class SceneText:
    def __init__(self, text="", x=10, y=10, font_size=50, color=BLACK):
        self.text = str(text)
        self.x = int(x)
        self.y = int(y)
        self.font_size = int(font_size)
        self.color = color
        self.active = True

    def update(self, text=None, x=None, y=None, font_size=None, color=None):
        if text is not None:
            self.text = str(text)
        if x is not None:
            self.x = int(x)
        if y is not None:
            self.y = int(y)
        if font_size is not None:
            self.font_size = int(font_size)
        if color is not None:
            self.color = color

    def draw(self):
        if self.active and self.text:
            DrawText(
                self.text.encode("utf-8"),
                self.x,
                self.y,
                self.font_size,
                self.color,
            )

    def unload(self):
        pass

"""Reusable drawing helpers and small widgets (Button, VerticalMenu)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pygame

from src import config as C
from src.utils.asset_loader import load_font

Color = tuple[int, int, int]


def draw_text(surface: pygame.Surface, text: str, size: int, color: Color,
              pos: tuple[int, int], anchor: str = "topleft", bold: bool = False) -> pygame.Rect:
    """Render ``text`` and place it so that ``anchor`` (a Rect attribute) is at ``pos``."""
    image = load_font(size, bold).render(text, True, color)
    rect = image.get_rect(**{anchor: pos})
    surface.blit(image, rect)
    return rect


def wrap_text(text: str, size: int, max_width: int, bold: bool = False) -> list[str]:
    font = load_font(size, bold)
    lines: list[str] = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split(" "):
            trial = f"{line} {word}".strip()
            if not line or font.size(trial)[0] <= max_width:
                line = trial
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def draw_wrapped(surface: pygame.Surface, text: str, size: int, color: Color,
                 topleft: tuple[int, int], max_width: int, bold: bool = False,
                 line_gap: int = 4) -> int:
    """Draw word-wrapped text and return the y coordinate just below it."""
    font = load_font(size, bold)
    y = topleft[1]
    for line in wrap_text(text, size, max_width, bold):
        surface.blit(font.render(line, True, color), (topleft[0], y))
        y += font.get_linesize() + line_gap
    return y


def draw_background(surface: pygame.Surface, t: float = 0.0) -> None:
    """Dark arcade background with a faint, slowly scrolling grid."""
    surface.fill(C.BG)
    w, h = surface.get_size()
    step = 80
    for x in range(0, w, step):
        pygame.draw.line(surface, C.GRID, (x, 0), (x, h))
    offset = int(t * 20) % step
    for y in range(-step + offset, h, step):
        pygame.draw.line(surface, C.GRID, (0, y), (w, y))


def draw_panel(surface: pygame.Surface, rect: pygame.Rect, border: Color = C.CYAN,
               fill: Color = C.PANEL, radius: int = 14, width: int = 2) -> None:
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    pygame.draw.rect(surface, border, rect, width=width, border_radius=radius)


class Button:
    """A clickable rectangle. ``action`` is called on left-click release."""

    def __init__(self, rect: pygame.Rect | tuple[int, int, int, int], label: str,
                 action: Callable[[], None], sublabel: str = "", accent: Color = C.CYAN,
                 size: int = 26) -> None:
        self.rect = pygame.Rect(rect)
        self.label = label
        self.sublabel = sublabel
        self.action = action
        self.accent = accent
        self.size = size
        self.hover = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos)
        elif (event.type == pygame.MOUSEBUTTONUP and event.button == 1
              and self.rect.collidepoint(event.pos)):
            self.action()
            return True
        return False

    def draw(self, surface: pygame.Surface, selected: bool = False) -> None:
        active = self.hover or selected
        fill = C.PANEL_LIGHT if active else C.PANEL
        border = self.accent if active else C.MUTED
        draw_panel(surface, self.rect, border=border, fill=fill, radius=12,
                   width=3 if active else 2)
        if self.sublabel:
            draw_text(surface, self.label, self.size, C.TEXT,
                      (self.rect.centerx, self.rect.centery - 12), "center", bold=True)
            draw_text(surface, self.sublabel, max(14, self.size - 12), C.MUTED,
                      (self.rect.centerx, self.rect.centery + 16), "center")
        else:
            draw_text(surface, self.label, self.size, C.TEXT, self.rect.center, "center",
                      bold=True)


@dataclass
class MenuItem:
    label: str
    action: Callable[[], None]
    sublabel: str = ""
    accent: Color = C.CYAN


class VerticalMenu:
    """Keyboard (Up/Down/Enter/Space) and mouse navigable list of buttons."""

    def __init__(self, items: list[MenuItem], center_x: int, top: int, width: int = 600,
                 item_height: int = 80, gap: int = 16, label_size: int = 30) -> None:
        self.buttons = [
            Button(pygame.Rect(center_x - width // 2, top + i * (item_height + gap), width,
                               item_height),
                   item.label, item.action, item.sublabel, item.accent, label_size)
            for i, item in enumerate(items)
        ]
        self.selected = 0

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_UP:
                self.selected = (self.selected - 1) % len(self.buttons)
                return True
            if event.key == pygame.K_DOWN:
                self.selected = (self.selected + 1) % len(self.buttons)
                return True
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                self.buttons[self.selected].action()
                return True
        elif event.type == pygame.MOUSEMOTION:
            for i, button in enumerate(self.buttons):
                if button.rect.collidepoint(event.pos):
                    self.selected = i
        for button in self.buttons:
            if button.handle_event(event):
                return True
        return False

    def draw(self, surface: pygame.Surface) -> None:
        for i, button in enumerate(self.buttons):
            button.draw(surface, selected=(i == self.selected))

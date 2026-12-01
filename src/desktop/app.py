"""Окно Tkinter: собирает ввод, ходит в сервис в отдельном потоке, показывает ответ."""
import json
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk

from src.desktop.client import ApiClient, ApiError

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
FIELDS = [
    ("country", "Страна", "Brazil"),
    ("gc_uca_km2_2025", "Площадь городского центра, км²", "50"),
    ("ex_010_bus_2025", "ex_010_bus_2025", "20"),
    ("ex_010_nre_2025", "ex_010_nre_2025", "5"),
    ("ge_elv_avg_2025", "Средняя высота, м (можно пусто)", "300"),
    ("tpa_names", "Охраняемые территории через «;»", "Parque A; Reserva B"),
]


class App(tk.Tk):
    def __init__(self, client: ApiClient):
        super().__init__()
        self.title("Сервис набора GHS-UCDB")
        self.client = client
        self.results = queue.Queue()
        self.entries = {}

        form = ttk.LabelFrame(self, text="Данные для предсказания")
        form.pack(fill="x", padx=12, pady=(12, 6))
        for row, (key, label, default) in enumerate(FIELDS):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=2)
            entry = ttk.Entry(form, width=36)
            entry.insert(0, default)
            entry.grid(row=row, column=1, padx=6, pady=2)
            self.entries[key] = entry

        group = ttk.Frame(self)
        group.pack(fill="x", padx=12, pady=6)
        ttk.Label(group, text="Группа (страна)").pack(side="left")
        self.group = ttk.Entry(group, width=24)
        self.group.insert(0, "Brazil")
        self.group.pack(side="left", padx=6)

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=12, pady=6)
        self.buttons = [
            ttk.Button(bar, text="Проверить сервер", command=self.on_health),
            ttk.Button(bar, text="Статистика группы", command=self.on_group),
            ttk.Button(bar, text="Топ признаков", command=self.on_top),
            ttk.Button(bar, text="Предсказать", command=self.on_predict),
        ]
        for button in self.buttons:
            button.pack(side="left", padx=(0, 6))

        self.output = tk.Text(self, width=70, height=14, wrap="word")
        self.output.pack(fill="both", expand=True, padx=12, pady=6)
        self.status = ttk.Label(self, text="Готово", anchor="w")
        self.status.pack(fill="x", padx=12, pady=(0, 10))
        self.after(100, self.poll)

    # --- кнопки: только собрать ввод и отправить ---
    def on_health(self):
        self.start(self.client.health)

    def on_group(self):
        name = self.group.get()
        self.start(lambda: self.client.group_stats(name))

    def on_top(self):
        self.start(lambda: self.client.top_features(5))

    def on_predict(self):
        self.start(lambda: self.client.predict(self.payload()))

    def payload(self) -> dict:
        """Ввод как есть: числа отправляются числами, а нечисловое сервис отклонит сам."""
        body = {}
        for key, _label, _default in FIELDS:
            text = self.entries[key].get().strip()
            if key in ("country", "tpa_names"):
                body[key] = text
            elif text == "" and key == "ge_elv_avg_2025":
                continue
            else:
                try:
                    body[key] = float(text.replace(",", "."))
                except ValueError:
                    body[key] = text
        return body

    # --- запрос в потоке и очередь результатов ---
    def start(self, call):
        for button in self.buttons:
            button.config(state="disabled")
        self.status.config(text="Запрос отправлен")
        threading.Thread(target=self.run, args=(call,), daemon=True).start()

    def run(self, call):
        try:
            self.results.put(("ok", call()))
        except ApiError as error:
            self.results.put(("error", str(error)))
        except Exception as error:  # непредвиденный сбой не должен глушить окно
            self.results.put(("error", f"Непредвиденная ошибка: {error}"))

    def poll(self):
        while not self.results.empty():
            kind, payload = self.results.get()
            for button in self.buttons:
                button.config(state="normal")
            self.output.delete("1.0", "end")
            if kind == "ok":
                self.output.insert("end", json.dumps(payload, ensure_ascii=False, indent=2))
                self.status.config(text="Ответ получен")
            else:
                self.output.insert("end", payload)
                self.status.config(text="Ошибка, см. сообщение выше")
        self.after(100, self.poll)


def main() -> None:
    App(ApiClient(API_URL)).mainloop()


if __name__ == "__main__":
    main()
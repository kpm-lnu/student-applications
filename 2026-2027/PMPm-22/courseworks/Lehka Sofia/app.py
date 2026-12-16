"""Вікно програми. Формули та методи знаходяться у matrices.py і solvers.py."""

import platform
import queue
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from matrices import FAMILIES, PARAMETERS, build_problem, build_all_problems
from matrices import demo_problem, load_problem
from solvers import METHODS, SETTINGS, CalculationCancelled
from experiments import run_experiment, save_results


BACKGROUND = "#edf1f6"
WHITE = "#ffffff"
TEXT = "#192b42"
MUTED = "#66788e"
BLUE = "#245ed7"
DEMO_1 = "Приклад 2 × 2"
DEMO_2 = "Приклад 3 × 3"
CUSTOM = "Система з файлів"

FAMILY_HINTS = {
    "Тридіагональна": "γ змінює масштаб коефіцієнтів. Порівняй MINRES і MINRES-J при γ = 1 та γ = 10000.",
    "Лапласіан": "σ зсуває власні значення. Діагональ дорівнює 4 − σ; n — кількість внутрішніх вузлів сітки.",
    "Сідлова": "Дві групи пов’язаних невідомих. γ змінює масштаб, а блоки визначають зв’язки між ними.",
    DEMO_1: "A = [[0, 1], [1, 0]], b = [1, 2]. Точний розв’язок: [2, 1]. MINRES-J тут недоступний: діагональ нульова.",
    DEMO_2: "Мала система з курсової. Точний розв’язок: [1, −1, 2]. Зручно звіряти обчислення вручну.",
    CUSTOM: "Завантаж матрицю Matrix Market (.mtx) і вектор b (.csv, .txt або .npy). Матриця має бути дійсною та симетричною.",
}

HELP_TEXT = """З ЧОГО ПОЧАТИ

1. Вибери «Приклад 3 × 3» і натисни «Розв’язати систему».
2. Перевір вектор x на вкладці «Задача»: очікується [1, −1, 2].
3. Вибери тридіагональну матрицю n = 400. Порівняй γ = 1 і γ = 10000.
4. Для повного дослідження познач усі чотири методи, обери 3 повтори та запусти «Усі 27 задач».

ЩО ОЗНАЧАЮТЬ ПОКАЗНИКИ

Нев’язка ρ = ||b − Ax||₂ / ||b||₂ показує, наскільки вектор x задовольняє систему. Якщо b = 0, використовується абсолютна норма нев’язки.

Похибка ε = ||x − x*||₂ / ||x*||₂ показує відхилення від відомого розв’язку. Для системи з файлів x* невідомий, тому в таблиці стоїть «—».

Статус «Досягнуто» означає ρ ≤ 10⁻⁸. Внутрішній допуск SciPy — 10⁻¹²: він використовується у правилах зупинки бібліотечних методів і не замінює цю перевірку.

Кількість ітерацій — кроки MINRES або внутрішні кроки GMRES. Для LU цей показник не застосовується.

Час — медіана сумарного часу підготовки й розв’язування. При трьох повторах це середній за порядком із трьох вимірів. Генерація матриці, малювання і додаткові запуски для графіків у цей час не входять.

Заповнення LU = (nnz(L) + nnz(U)) / nnz(A). Це співвідношення кількості ненульових елементів, а не виміряна оперативна пам’ять.

ЯК ЧИТАТИ ГРАФІКИ

Для MINRES і MINRES-J фактичну нев’язку обчислено після кожної ітерації. Для GMRES — після циклу перезапуску; осі цих графіків мають різні одиниці. Невдалий запуск також показується. Історії збираються окремо від вимірювання часу.

ЯК ВЛАШТОВАНО КОД

matrices.py — створює A, контрольний розв’язок x* і праву частину b = Ax*.
solvers.py — викликає один метод SciPy та перевіряє отриманий вектор.
experiments.py — повторює запуски, знаходить медіани й зберігає дані.
verify.py — заново рахує нев’язки та похибки зі збережених матриць і векторів.
app.py — показує вікно та передає вибрані параметри до цих функцій.

Докладні пояснення: README.md і WALKTHROUGH.md у папці програми.
"""


def number(value, scientific=False):
    """Однаковий зрозумілий запис чисел у таблиці."""
    if value is None:
        return "—"
    return f"{value:.2e}" if scientific else f"{value:.3f}"


class SLARApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Лабораторія СЛАР")
        width = min(1320, self.winfo_screenwidth() - 60)
        height = min(880, self.winfo_screenheight() - 80)
        self.geometry(f"{width}x{height}")
        self.minsize(min(1024, width), min(640, height))
        self.configure(bg=BACKGROUND)
        self.font_name = "Segoe UI" if platform.system() == "Windows" else "DejaVu Sans"

        self.family = tk.StringVar(value=FAMILIES[0])
        self.size = tk.StringVar(value="100")
        self.parameter = tk.StringVar(value="1")
        self.repeats = tk.StringVar(value="3")
        self.selected_methods = {method: tk.BooleanVar(value=True) for method in METHODS}
        self.status = tk.StringVar(value="Вибери задачу та запусти обчислення.")
        self.summary = tk.StringVar(value="Результатів поки немає")
        self.context = tk.StringVar(value="Тридіагональна матриця • n = 100 • γ = 1")
        self.hint = tk.StringVar()
        self.records = []
        self.imported_problem = None
        self.current_problem = None
        self.busy = False
        self.messages = queue.Queue()
        self.cancel_event = threading.Event()
        self.input_widgets = []

        self._styles()
        self._layout()
        self._family_changed()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(80, self._poll)

    def _styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", font=(self.font_name, 10), foreground=TEXT)
        style.configure("TFrame", background=WHITE)
        style.configure("TLabel", background=WHITE, foreground=TEXT)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Section.TLabel", font=(self.font_name, 11, "bold"))
        style.configure("TButton", padding=(11, 8), background="#e9eff8", borderwidth=0)
        style.map("TButton", background=[("active", "#dce6f5"), ("disabled", "#edf0f4")])
        style.configure("Primary.TButton", foreground=WHITE, background=BLUE,
                        font=(self.font_name, 10, "bold"))
        style.map("Primary.TButton", foreground=[("disabled", "#8392a8")],
                  background=[("disabled", "#dde5f1"), ("active", "#174bb8")])
        style.configure("TCombobox", padding=6, fieldbackground=WHITE)
        style.map("TCombobox", fieldbackground=[("readonly", WHITE)])
        style.configure("TSpinbox", padding=6)
        style.configure("TCheckbutton", background=WHITE, padding=(0, 4))
        style.configure("TNotebook", background=WHITE, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(16, 10), background="#eef2f8")
        style.map("TNotebook.Tab", background=[("selected", WHITE)],
                  foreground=[("selected", BLUE)])
        style.configure("Treeview", background=WHITE, fieldbackground=WHITE,
                        rowheight=36, borderwidth=0, font=(self.font_name, 9))
        style.configure("Treeview.Heading", background="#eef3fa", padding=(5, 10),
                        font=(self.font_name, 9, "bold"), borderwidth=0)
        style.map("Treeview", background=[("selected", "#dce9ff")],
                  foreground=[("selected", TEXT)])
        style.configure("Horizontal.TProgressbar", background=BLUE,
                        troughcolor="#e4eaf3", borderwidth=0, thickness=7)

    def _layout(self):
        header = tk.Frame(self, bg=BACKGROUND)
        header.pack(fill="x", padx=24, pady=(20, 14))
        tk.Label(header, text="Лабораторія СЛАР", bg=BACKGROUND, fg=TEXT,
                 font=(self.font_name, 23, "bold")).pack(anchor="w")
        tk.Label(header, text="Розріджені симетричні системи: від матриці до перевіреного розв’язку",
                 bg=BACKGROUND, fg=MUTED, font=(self.font_name, 10)).pack(anchor="w", pady=(3, 0))

        body = tk.Frame(self, bg=BACKGROUND)
        body.pack(fill="both", expand=True, padx=20)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        sidebar_area = ttk.Frame(body)
        sidebar_area.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        sidebar_canvas = tk.Canvas(sidebar_area, width=284, bg=WHITE, highlightthickness=0)
        sidebar_scroll = ttk.Scrollbar(sidebar_area, command=sidebar_canvas.yview)
        sidebar_scroll.pack(side="right", fill="y")
        sidebar_canvas.configure(yscrollcommand=sidebar_scroll.set)
        sidebar_canvas.pack(side="left", fill="both", expand=True)
        sidebar = ttk.Frame(sidebar_canvas, padding=16)
        sidebar_window = sidebar_canvas.create_window((0, 0), window=sidebar, anchor="nw")
        sidebar.bind("<Configure>", lambda _event: sidebar_canvas.configure(
            scrollregion=sidebar_canvas.bbox("all")))
        sidebar_canvas.bind("<Configure>", lambda event: sidebar_canvas.itemconfigure(
            sidebar_window, width=event.width))
        sidebar.columnconfigure(0, weight=1)
        self._sidebar(sidebar)

        main = ttk.Frame(body, padding=(18, 18))
        main.grid(row=0, column=1, sticky="nsew")
        top = ttk.Frame(main)
        top.pack(fill="x", pady=(0, 14))
        ttk.Label(top, textvariable=self.context, style="Section.TLabel").pack(side="left")
        self.save_button = ttk.Button(top, text="Зберегти результати", command=self._save, state="disabled")
        self.save_button.pack(side="right", padx=(10, 0))
        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill="both", expand=True)
        self._results_tab()
        self._chart_tab()
        self.problem_text = self._text_tab("Задача", monospace=True)
        self.help_text = self._text_tab("Пояснення")
        self._write_text(self.help_text, HELP_TEXT)

        footer = tk.Frame(self, bg=BACKGROUND)
        footer.pack(fill="x", padx=24, pady=(12, 16))
        ttk.Label(footer, textvariable=self.status, background=BACKGROUND,
                  foreground=MUTED).pack(anchor="w", pady=(0, 7))
        self.progress = ttk.Progressbar(footer, mode="determinate")
        self.progress.pack(fill="x")

    def _sidebar(self, frame):
        ttk.Label(frame, text="Налаштування задачі", style="Section.TLabel").grid(row=0, sticky="w")
        ttk.Label(frame, text="Тип матриці", style="Muted.TLabel").grid(row=1, sticky="w", pady=(18, 5))
        self.family_box = ttk.Combobox(frame, textvariable=self.family, state="readonly", width=23,
                                      values=(*FAMILIES, DEMO_1, DEMO_2, CUSTOM))
        self.family_box.grid(row=2, sticky="ew")
        self.family_box.bind("<<ComboboxSelected>>", self._family_changed)
        ttk.Label(frame, text="Кількість невідомих n", style="Muted.TLabel").grid(row=3, sticky="w", pady=(14, 5))
        self.size_box = ttk.Combobox(frame, textvariable=self.size, values=(100, 400, 1600), state="readonly")
        self.size_box.grid(row=4, sticky="ew")
        self.size_box.bind("<<ComboboxSelected>>", self._preview)
        self.parameter_label = ttk.Label(frame, text="Масштаб γ", style="Muted.TLabel")
        self.parameter_label.grid(row=5, sticky="w", pady=(14, 5))
        self.parameter_box = ttk.Combobox(frame, textvariable=self.parameter, state="readonly")
        self.parameter_box.grid(row=6, sticky="ew")
        self.parameter_box.bind("<<ComboboxSelected>>", self._preview)
        ttk.Label(frame, textvariable=self.hint, style="Muted.TLabel", wraplength=255,
                  justify="left").grid(row=7, sticky="ew", pady=(10, 14))

        ttk.Separator(frame).grid(row=8, sticky="ew", pady=(0, 13))
        ttk.Label(frame, text="Методи", style="Section.TLabel").grid(row=9, sticky="w")
        method_frame = ttk.Frame(frame)
        method_frame.grid(row=10, sticky="ew", pady=(5, 12))
        for index, method in enumerate(METHODS):
            check = ttk.Checkbutton(method_frame, text=method, variable=self.selected_methods[method])
            check.grid(row=index // 2, column=index % 2, sticky="w", padx=(0, 12))
            self.input_widgets.append(check)
        repeat_row = ttk.Frame(frame)
        repeat_row.grid(row=11, sticky="ew")
        ttk.Label(repeat_row, text="Повтори для часу", style="Muted.TLabel").pack(side="left")
        self.repeat_box = ttk.Spinbox(repeat_row, from_=1, to=9, width=3, textvariable=self.repeats)
        self.repeat_box.pack(side="right")
        ttk.Label(frame, text="За 3 повторів показуємо медіану.", style="Muted.TLabel",
                  wraplength=255).grid(row=12, sticky="w", pady=(6, 16))
        self.run_button = ttk.Button(frame, text="Розв’язати систему", style="Primary.TButton",
                                     command=self._run_one)
        self.run_button.grid(row=13, sticky="ew")
        self.batch_button = ttk.Button(frame, text="Усі 27 задач", command=self._run_all)
        self.batch_button.grid(row=14, sticky="ew", pady=(8, 0))
        self.stop_button = ttk.Button(frame, text="Зупинити", command=self._stop, state="disabled")
        self.stop_button.grid(row=15, sticky="ew", pady=(8, 0))
        self.import_button = ttk.Button(frame, text="Відкрити A та b з файлів…", command=self._import)
        self.import_button.grid(row=17, sticky="ew", pady=(18, 0))
        frame.rowconfigure(16, weight=1)
        self.input_widgets += [self.family_box, self.size_box, self.parameter_box, self.repeat_box,
                               self.run_button, self.batch_button, self.import_button]

    def _results_tab(self):
        tab = ttk.Frame(self.notebook, padding=(0, 12))
        self.notebook.add(tab, text="Результати")
        ttk.Label(tab, textvariable=self.summary, style="Muted.TLabel").pack(anchor="w", pady=(0, 10))
        table_frame = ttk.Frame(tab)
        table_frame.pack(fill="both", expand=True)
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        columns = ("family", "n", "parameter", "method", "iterations", "rho", "error", "time", "status")
        self.table = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="browse")
        labels = ("Матриця", "n", "Параметр", "Метод", "Ітерації", "Нев’язка ρ", "Похибка ε", "Час, мс", "Статус")
        widths = (130, 46, 76, 96, 66, 96, 96, 78, 94)
        for column, label, width in zip(columns, labels, widths):
            self.table.heading(column, text=label)
            self.table.column(column, width=width, minwidth=width, stretch=column == "family",
                              anchor="w" if column in ("family", "method", "status") else "e")
        self.table.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(table_frame, orient="horizontal", command=self.table.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.table.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.table.tag_configure("success", foreground="#14715a")
        self.table.tag_configure("not_converged", foreground="#a35f08")
        self.table.tag_configure("unavailable", foreground="#798494")
        self.table.bind("<<TreeviewSelect>>", self._selected)
        ttk.Label(tab, text="Обери рядок, щоб переглянути подробиці, задачу та її графіки.",
                  style="Muted.TLabel").pack(anchor="w", pady=(12, 8))
        self.details = tk.Text(tab, height=5, wrap="word", bg="#f3f6fb", fg=TEXT,
                               relief="flat", padx=12, pady=10, font=(self.font_name, 10))
        self.details.pack(fill="x")
        self._write_text(self.details, "Тут з’являться час підготовки, час розв’язування та заповнення LU.")

    def _chart_tab(self):
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="Збіжність")
        self.figure = Figure(figsize=(9, 5), dpi=100, facecolor=WHITE)
        self.axes = self.figure.subplots(1, 2)
        self.chart = FigureCanvasTkAgg(self.figure, master=tab)
        self.chart.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.chart, tab, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill="x")
        ttk.Label(tab, text="Фактична нев’язка початкової системи. Графіки побудовано окремо від вимірювання часу.",
                  style="Muted.TLabel", wraplength=800).pack(anchor="w", pady=(8, 0))
        self._plot(None)

    def _text_tab(self, label, monospace=False):
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text=label)
        text = tk.Text(tab, wrap="none" if monospace else "word", bg=WHITE, fg=TEXT,
                       relief="flat", padx=10, pady=10, spacing3=7,
                       font=("Consolas" if platform.system() == "Windows" else "DejaVu Sans Mono", 10)
                       if monospace else (self.font_name, 11))
        scroll = ttk.Scrollbar(tab, command=text.yview)
        scroll.pack(side="right", fill="y")
        text.configure(yscrollcommand=scroll.set)
        if monospace:
            horizontal = ttk.Scrollbar(tab, orient="horizontal", command=text.xview)
            horizontal.pack(side="bottom", fill="x")
            text.configure(xscrollcommand=horizontal.set)
        text.pack(fill="both", expand=True)
        return text

    @staticmethod
    def _write_text(widget, value):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def _family_changed(self, _event=None):
        family = self.family.get()
        self.hint.set(FAMILY_HINTS[family])
        generated = family in FAMILIES
        self.size_box.configure(state="readonly" if generated and not self.busy else "disabled")
        self.parameter_box.configure(state="readonly" if generated and not self.busy else "disabled")
        if generated:
            values = PARAMETERS[family]
            self.parameter_box.configure(values=[f"{v:g}" for v in values])
            self.parameter.set(f"{values[0]:g}")
            self.parameter_label.configure(text="Зсув σ" if family == "Лапласіан" else "Масштаб γ")
        else:
            self.parameter_label.configure(text="Параметр задається прикладом")
            self.parameter.set("—")
        self._preview()

    def _problem(self):
        family = self.family.get()
        if family in FAMILIES:
            return build_problem(family, int(self.size.get()), float(self.parameter.get()))
        if family in (DEMO_1, DEMO_2):
            return demo_problem(1 if family == DEMO_1 else 2)
        if self.imported_problem is None:
            raise ValueError("Спочатку відкрий файли матриці A та вектора b.")
        return self.imported_problem

    def _preview(self, _event=None):
        try:
            problem = self._problem()
        except ValueError as error:
            self.context.set(self.family.get())
            self._write_text(self.problem_text, str(error))
            return
        self.current_problem = problem
        self._show_problem(problem)

    def _show_problem(self, problem, record=None):
        parameter_name = problem.get("parameter_name")
        symbol = "γ" if parameter_name == "gamma" else "σ"
        parameter_text = f" • {symbol} = {problem['parameter']:g}" if parameter_name else ""
        self.context.set(f"{problem['family']} • n = {problem['n']}{parameter_text}")
        A, b = problem["A"], problem["b"]
        count = min(8, problem["n"])
        text = [self.context.get(), f"Ненульових елементів: {A.nnz}",
                f"Частка ненульових: {100 * A.nnz / problem['n']**2:.3f}%", "",
                f"A: перші {count} рядків і стовпців", np.array2string(A[:count, :count].toarray(),
                precision=4, suppress_small=False, max_line_width=94), "",
                f"b: перші {count} компонент", np.array2string(b[:count], precision=6, max_line_width=94)]
        if problem["x_exact"] is not None:
            text += ["", "Відомий розв’язок x*:", np.array2string(problem["x_exact"][:count], precision=6)]
        if record is not None and record.get("x") is not None:
            text += ["", f"Розв’язок {record['method']}:", np.array2string(record["x"][:count], precision=6)]
        if problem["n"] > count:
            text += ["", "Показано початок матриці та векторів. Експорт зберігає їх повністю."]
        self._write_text(self.problem_text, "\n".join(text))

    def _run_one(self):
        try:
            problems = [self._problem()]
        except (ValueError, OSError) as error:
            messagebox.showerror("Перевір параметри", str(error), parent=self)
            return
        self._start(problems)

    def _run_all(self):
        self._start(build_all_problems())

    def _start(self, problems):
        if self.busy:
            return
        methods = [method for method in METHODS if self.selected_methods[method].get()]
        try:
            repeats = int(self.repeats.get())
            if not methods:
                raise ValueError("Познач хоча б один метод.")
            if not 1 <= repeats <= 9:
                raise ValueError("Кількість повторів має бути від 1 до 9.")
        except ValueError as error:
            messagebox.showerror("Перевір налаштування", str(error), parent=self)
            return
        self.records.clear()
        self.table.delete(*self.table.get_children())
        self.summary.set("Виконуємо обчислення…")
        self.cancel_event.clear()
        self.progress.configure(value=0, maximum=len(problems) * len(methods) * repeats)
        self._set_busy(True)
        self.save_button.configure(state="disabled")
        self.notebook.select(0)
        self._plot(None)
        self._write_text(self.details, "Перші результати з’являться після завершення методу.")

        # Потік лише обчислює. Віджети оновлює головний потік через чергу повідомлень.
        def worker():
            try:
                run_experiment(problems, methods=methods, repeats=repeats,
                               on_result=lambda result: self.messages.put(("result", result)),
                               on_progress=lambda done, total, label: self.messages.put(("progress", (done, total, label))),
                               cancelled=self.cancel_event.is_set)
                self.messages.put(("done", "Обчислення завершено."))
            except CalculationCancelled:
                self.messages.put(("done", "Зупинено. Завершені результати можна зберегти."))
            except Exception as error:
                self.messages.put(("error", str(error)))
        threading.Thread(target=worker, daemon=True).start()

    def _set_busy(self, busy):
        self.busy = busy
        for widget in self.input_widgets:
            if isinstance(widget, ttk.Combobox):
                widget.configure(state="disabled" if busy else "readonly")
            else:
                widget.configure(state="disabled" if busy else "normal")
        if not busy and self.family.get() not in FAMILIES:
            self.size_box.configure(state="disabled")
            self.parameter_box.configure(state="disabled")
        self.stop_button.configure(state="normal" if busy else "disabled")
        if busy:
            self.status.set("Обчислення розпочато. Вікно залишається доступним.")

    def _stop(self):
        self.cancel_event.set()
        self.stop_button.configure(state="disabled")
        self.status.set("Зупиняємо обчислення…")

    def _poll(self):
        try:
            while True:
                kind, data = self.messages.get_nowait()
                if kind == "result":
                    self._add_result(data)
                elif kind == "progress":
                    done, total, label = data
                    self.progress.configure(value=done, maximum=total)
                    self.status.set(f"{done}/{total} вимірів. {label}")
                elif kind in ("done", "error"):
                    self._set_busy(False)
                    self.status.set(data if kind == "done" else f"Помилка: {data}")
                    self.save_button.configure(state="normal" if self.records else "disabled")
                    if self.records:
                        self.table.selection_set(str(len(self.records) - 1))
                        self._selected()
                    if kind == "error":
                        messagebox.showerror("Не вдалося завершити", data, parent=self)
        except queue.Empty:
            pass
        self.after(80, self._poll)

    def _add_result(self, record):
        index = len(self.records)
        self.records.append(record)
        problem = record["problem"]
        parameter = problem.get("parameter")
        symbol = "γ" if problem.get("parameter_name") == "gamma" else "σ"
        param_text = f"{symbol}={parameter:g}" if parameter is not None else "—"
        status = record.get("status", "success" if record.get("success") else "not_converged")
        status_text = {"success": "Досягнуто", "not_converged": "Не досягнуто", "unavailable": "Недоступно"}.get(status, status)
        iterations = record.get("iterations")
        values = (problem["family"], problem["n"], param_text, record["method"],
                  "—" if iterations is None else f"{iterations:g}", number(record.get("rho"), True),
                  number(record.get("error"), True), number(record.get("total_ms")), status_text)
        self.table.insert("", "end", iid=str(index), values=values, tags=(status,))
        self.table.see(str(index))
        successful = sum(bool(r.get("success")) for r in self.records)
        unavailable = sum(r.get("status") == "unavailable" for r in self.records)
        cases = len({r["problem"]["id"] for r in self.records})
        self.summary.set(f"Задач: {cases}     Результатів: {len(self.records)}     Допуск виконано: {successful}     Недоступно: {unavailable}")

    def _selected(self, _event=None):
        selection = self.table.selection()
        if not selection:
            return
        record = self.records[int(selection[0])]
        self._show_problem(record["problem"], record)
        text = f"{record['method']}   |   Підготовка: {number(record.get('prepare_ms'))} мс   |   Розв’язування: {number(record.get('solve_ms'))} мс\n"
        text += f"Повторів: {record.get('repeats', 1)}. Час у таблиці — медіана. "
        if record.get("fill_ratio") is not None:
            text += f"Заповнення LU: {record['fill_ratio']:.2f}. "
        text += "\n" + (record.get("message") or "Перевірено підстановкою в початкову систему.")
        if not np.any(record["problem"]["b"]):
            text += "\nДля b = 0 показано абсолютну норму нев’язки."
        self._write_text(self.details, text)
        self._plot(record["problem"]["id"])

    def _plot(self, problem_id):
        colors = {"MINRES": BLUE, "MINRES-J": "#099478", "GMRES(50)": "#cf8420"}
        selected = [r for r in self.records if r["problem"]["id"] == problem_id]
        absolute = bool(selected) and not np.any(selected[0]["problem"]["b"])
        positive = [v for r in selected for v in (r.get("history") or {}).get("y", []) if v > 0]
        # Нуль не має логарифма. Показуємо його нижче найменшої додатної точки.
        floor = max(np.finfo(float).tiny, min([1e-16] + positive) / 10)
        for ax, title, xlabel in zip(self.axes, ("MINRES і MINRES-J", "GMRES(50)"),
                                     ("Ітерація", "Цикл перезапуску")):
            ax.clear()
            ax.set_title(title, fontsize=11, pad=12, color=TEXT)
            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel("Абсолютна нев’язка" if absolute else "Відносна нев’язка", fontsize=10)
            ax.set_yscale("log")
            ax.axhline(SETTINGS["threshold"], color="#8795a8", linestyle="--", linewidth=1,
                       label="Поріг 10⁻⁸")
            ax.grid(True, which="major", color="#e5eaf1", linewidth=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            has_zero = False
            for record in selected:
                history = record.get("history")
                if not history:
                    continue
                is_gmres = record["method"] == "GMRES(50)"
                if is_gmres != (ax is self.axes[1]):
                    continue
                has_zero = has_zero or any(value == 0 for value in history["y"])
                ax.plot(history["x"], np.maximum(history["y"], floor),
                        label=record["method"], color=colors.get(record["method"], BLUE), linewidth=1.8)
            if has_zero:
                ax.text(0.02, 0.03, "ρ = 0 показано внизу шкали", transform=ax.transAxes,
                        fontsize=8, color=MUTED)
            ax.relim()
            ax.autoscale_view()
            if len(ax.lines) == 1:
                ax.text(0.5, 0.5, "Історії ще немає", ha="center", va="center", transform=ax.transAxes, color=MUTED)
                ax.set_xlim(0, 1)
                ax.set_ylim(1e-12, 2)
            else:
                ax.legend(fontsize=8, frameon=False)
        if selected:
            problem = selected[0]["problem"]
            label = f"{problem['family']} • n = {problem['n']}"
            if problem.get("parameter_name"):
                symbol = "γ" if problem["parameter_name"] == "gamma" else "σ"
                label += f" • {symbol} = {problem['parameter']:g}"
            self.figure.suptitle(label, fontsize=12, color=TEXT)
        else:
            self.figure.suptitle("")
        self.figure.tight_layout(pad=2.2)
        self.chart.draw_idle()

    def _import(self):
        matrix_path = filedialog.askopenfilename(parent=self, title="Вибери матрицю A",
                                                filetypes=[("Matrix Market", "*.mtx")])
        if not matrix_path:
            return
        rhs_path = filedialog.askopenfilename(parent=self, title="Вибери вектор правої частини b",
                                             filetypes=[("Вектор", "*.csv *.txt *.npy"), ("Усі файли", "*.*")])
        if not rhs_path:
            return
        try:
            self.imported_problem = load_problem(matrix_path, rhs_path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Не вдалося відкрити систему", str(error), parent=self)
            return
        self.family.set(CUSTOM)
        self._family_changed()
        self.notebook.select(2)
        self.status.set("Систему завантажено. Обери методи та запусти обчислення.")

    def _save(self):
        destination = filedialog.askdirectory(parent=self, title="Куди зберегти результати?")
        if not destination:
            return
        folder = Path(destination) / datetime.now().strftime("slar_%Y%m%d_%H%M%S")
        try:
            save_results(self.records, folder)
            selection = self.table.selection()
            if selection:
                problem_id = self.records[int(selection[0])]["problem"]["id"]
                self.figure.savefig(folder / f"residuals_{problem_id}.png", dpi=160)
        except (OSError, ValueError) as error:
            messagebox.showerror("Не вдалося зберегти", str(error), parent=self)
            return
        self.status.set(f"Результати збережено: {folder}")
        messagebox.showinfo("Готово", f"Таблицю, матриці, розв’язки та графік збережено:\n{folder}", parent=self)

    def _close(self):
        self.cancel_event.set()
        self.destroy()


if __name__ == "__main__":
    SLARApp().mainloop()

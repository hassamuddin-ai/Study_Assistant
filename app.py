# ------------------------------------------------------------
# app.py  (A1 — ChatGPT Dark Modern UI with Hidden Dual Models)
# ------------------------------------------------------------

import os
import threading
import tkinter as tk
import customtkinter as ctk
from tkinter import filedialog, scrolledtext, messagebox

import ai_study_assistant2 as backend   # <---- USE UPDATED BACKEND

MODEL_DIR = "t5_finetuned"              # main trained model
INDEX_PATH = "./faiss_index/index.faiss"
META_PATH  = "./faiss_index/meta.json"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


# -----------------------------------------------------------
# SPINNER (ChatGPT Style)
# -----------------------------------------------------------
class Spinner(ctk.CTkLabel):
    def __init__(self, master):
        super().__init__(master, text="⟳", font=("Arial", 22))
        self.running = False

    def start(self):
        self.running = True
        self._rotate()

    def stop(self):
        self.running = False

    def _rotate(self):
        if not self.running:
            return
        current = self.cget("text")
        if current == "⟳":
            self.configure(text="⟲")
        else:
            self.configure(text="⟳")
        self.after(350, self._rotate)


# -----------------------------------------------------------
# MAIN APP
# -----------------------------------------------------------
class App(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("AI Study Assistant — A1 ChatGPT Dark Edition")
        self.geometry("1200x720")
        self.minsize(1000, 600)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # STATE
        self.history = backend.ChatHistory()
        self.index = None
        self.meta = None
        self.current_doc_text = ""

        # LEFT PANEL
        self.side_frame = ctk.CTkFrame(self, corner_radius=15)
        self.side_frame.grid(row=0, column=0, sticky="nswe", padx=(12, 6), pady=12)
        self._build_side()

        # CENTER CHAT
        self.chat_frame = ctk.CTkFrame(self, corner_radius=15)
        self.chat_frame.grid(row=0, column=1, sticky="nswe", padx=6, pady=12)
        self.chat_frame.grid_rowconfigure(0, weight=1)
        self.chat_frame.grid_columnconfigure(0, weight=1)
        self._build_chat()

        # RIGHT PANEL
        self.right_frame = ctk.CTkFrame(self, corner_radius=15)
        self.right_frame.grid(row=0, column=2, sticky="nswe", padx=(6, 12), pady=12)
        self._build_right()

        # Load previous index
        if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
            try:
                self.index = backend.load_index(INDEX_PATH)
                self.meta  = backend.load_metas(META_PATH)
            except:
                pass

    # -------------------------------------------------------
    # SIDE PANEL (Conversations)
    # -------------------------------------------------------
    def _build_side(self):
        label = ctk.CTkLabel(self.side_frame, text="Conversations", anchor="w")
        label.pack(padx=10, pady=10)

        self.convo_list = tk.Listbox(
            self.side_frame, bg="#1a1c1f", fg="white", bd=0, highlightthickness=0
        )
        self.convo_list.pack(fill="both", expand=True, padx=10, pady=10)

    # -------------------------------------------------------
    # CHAT AREA
    # -------------------------------------------------------
    def _build_chat(self):

        self.chat_display = scrolledtext.ScrolledText(
            self.chat_frame, wrap=tk.WORD, bg="#0f1115", fg="#f5f5f5",
            insertbackground="white", bd=0, padx=12, pady=12,
            font=("Segoe UI", 12)
        )
        self.chat_display.grid(row=0, column=0, sticky="nswe", padx=12, pady=(12, 6))
        self.chat_display.config(state=tk.DISABLED)

        input_frame = ctk.CTkFrame(self.chat_frame)
        input_frame.grid(row=1, column=0, sticky="we", padx=12, pady=(0, 12))
        input_frame.grid_columnconfigure(0, weight=1)

        self.input_box = ctk.CTkEntry(
            input_frame, placeholder_text="Ask something…",
            corner_radius=12, height=40
        )
        self.input_box.grid(row=0, column=0, sticky="we", padx=(0, 8))

        send_btn = ctk.CTkButton(
            input_frame, text="Send", width=80, command=self._on_send
        )
        send_btn.grid(row=0, column=1)

    # -------------------------------------------------------
    # RIGHT PANEL (TOOLS)
    # -------------------------------------------------------
    def _build_right(self):
        ctk.CTkLabel(self.right_frame, text="Tools").pack(pady=10)

        self.enable_rag = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            self.right_frame, text="Enable RAG", variable=self.enable_rag
        ).pack(pady=6)

        ctk.CTkButton(self.right_frame, text="Upload Document", command=self._upload).pack(pady=6)
        ctk.CTkButton(self.right_frame, text="Summarize", command=self._summarize).pack(pady=6)
        ctk.CTkButton(self.right_frame, text="Notes", command=self._notes).pack(pady=6)
        ctk.CTkButton(self.right_frame, text="Clear", command=self._clear).pack(pady=6)

        self.doc_label = ctk.CTkLabel(self.right_frame, text="No document", wraplength=200)
        self.doc_label.pack(pady=6)

    # -------------------------------------------------------
    # CHAT LOGIC
    # -------------------------------------------------------
    def _on_send(self):
        q = self.input_box.get().strip()
        if not q: return
        self.input_box.delete(0, tk.END)

        self._append("You", q, color="#4ea1ff")
        spinner = Spinner(self.chat_frame)
        spinner.grid(row=2, column=0)
        spinner.start()

        thread = threading.Thread(target=self._answer, args=(q, spinner))
        thread.start()

    def _answer(self, q, spinner):
        try:
            if self.enable_rag.get() and self.index:
                ans = backend.full_ai_pipeline(
                    question=q, context_from_rag=True, index=self.index, meta=self.meta
                )
            else:
                ans = backend.full_ai_pipeline(q, context="")
        except Exception as e:
            ans = f"Error: {e}"

        spinner.stop()
        spinner.destroy()
        self._append("AI", ans, color="#65d48e")

    def _append(self, who, text, color="#ffffff"):
        self.history.add(who.lower(), text)

        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.insert(tk.END, f"{who}:\n", ("role",))
        self.chat_display.insert(tk.END, text + "\n\n", ("msg",))
        self.chat_display.tag_config("role", foreground=color, font=("Segoe UI", 12, "bold"))
        self.chat_display.tag_config("msg", foreground="#e8e8e8")
        self.chat_display.config(state=tk.DISABLED)
        self.chat_display.see(tk.END)

    # -------------------------------------------------------
    # RAG / INGESTION
    # -------------------------------------------------------
    def _upload(self):
        path = filedialog.askopenfilename(
            filetypes=[("Docs", "*.pdf *.docx *.pptx *.txt *.jpg *.png *.jpeg")]
        )
        if not path: return
        self.doc_label.configure(text="Processing…")

        def run():
            try:
                idx, meta = backend.ingest_document(path, INDEX_PATH, META_PATH)
                self.index = idx
                self.meta = meta
                self.doc_label.configure(text="Loaded")
            except Exception as e:
                messagebox.showerror("Error", str(e))

        threading.Thread(target=run).start()

    # -------------------------------------------------------
    def _summarize(self):
        if not self.meta:
            messagebox.showinfo("No document", "Upload a document first.")
            return
        big = " ".join(m["text"] for m in self.meta[:20])
        self._append("You", "Summarize the document.")

        spinner = Spinner(self.chat_frame)
        spinner.grid(row=2, column=0)
        spinner.start()

        def run():
            ans = backend.summarize_text(big)
            spinner.stop()
            spinner.destroy()
            self._append("AI", ans)

        threading.Thread(target=run).start()

    def _notes(self):
        if not self.meta:
            messagebox.showinfo("No document", "Upload a document first.")
            return
        big = " ".join(m["text"] for m in self.meta[:40])
        self._append("You", "Make notes.")

        spinner = Spinner(self.chat_frame)
        spinner.grid(row=2, column=0)
        spinner.start()

        def run():
            ans = backend.generate_notes(big)
            spinner.stop()
            spinner.destroy()
            self._append("AI", ans)

        threading.Thread(target=run).start()

    # -------------------------------------------------------
    def _clear(self):
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.delete("1.0", tk.END)
        self.chat_display.config(state=tk.DISABLED)
        self.history = backend.ChatHistory()

# -----------------------------------------------------------
if __name__ == "__main__":
    App().mainloop()

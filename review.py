"""Non-destructive, score-aware particle review and its compact Tk panel."""
from collections import Counter
from itertools import islice
from math import isfinite
import tkinter as tk
from tkinter import ttk

from model import value

KEEP = "keep"
REJECT = "reject"
UNSURE = "unsure"
LABELS = (KEEP, REJECT, UNSURE)
CURRENT_TOMO = "Current tomogram"
ALL_TOMOS = "All tomograms"
NO_SCORE = "Tomogram order"
PRIORITY_COLUMNS = (
    "rlnAutopickFigureOfMerit", "rlnScore", "rlnParticleScore",
    "rlnMaxValueProbDistribution", "rlnLogLikeliContribution",
)


def number(token):
    try:
        n = float(value(token))
    except (ValueError, TypeError, AttributeError):
        return None
    return n if isfinite(n) else None


class ReviewQueue:
    """Cache the ordered queue; changing marks does not re-sort it."""

    def __init__(self, project):
        self.project = project
        self.marks = {}
        self.current = None
        self._key = None
        self._order = []
        self._index = {}
        self._score_key = None
        self._score_columns = ()

    @property
    def score_columns(self):
        # Search common score labels first, including numeric columns with
        # missing values at the head. Sample the other columns for custom scores.
        key = self.project.mark
        if key == self._score_key:
            return self._score_columns
        rows = self.project.rows
        sample = list(islice(rows.values(), 256))
        names = [c for c in self.project.cols if c not in (
            self.project.name_col,*self.project.coord_cols)]
        known = [c for c in PRIORITY_COLUMNS if c in names]
        other = [c for c in names if c not in known and (
            "score" in c.lower() or any(number(r[self.project.ind[c]]) is not None for r in sample))]
        self._score_columns = tuple(known + sorted(other,key=lambda name:("score" not in name.lower(),name)))
        self._score_key = key
        return self._score_columns

    def score_value(self, i, column):
        row = self.project.rows.get(i)
        ix = self.project.ind.get(column)
        return number(row[ix]) if row is not None and ix is not None else None

    def _ordered(self, tomo=None, score=None, cutoff=None, eligible_tomos=None):
        classes = None if eligible_tomos is None else frozenset(eligible_tomos)
        if score in ("",NO_SCORE):
            score = None
        if score is not None and score not in self.project.ind:
            raise ValueError(f"No STAR column named {score}.")
        if cutoff is not None:
            cutoff = number(str(cutoff))
            if cutoff is None:
                raise ValueError("Enter a finite score cutoff or leave it blank.")
        key = self.project.mark,tomo,score,cutoff,classes
        if key == self._key:
            return self._order
        if tomo is not None:
            candidates = self.project.groups.get(tomo, ()) if classes is None or tomo in classes else ()
        else:
            candidates = [i for i in self.project.rows if classes is None or self.project.by_id[i] in classes]
        if score is not None:
            def position(i):
                score_i = self.score_value(i,score)
                distance = math_metric(score_i,cutoff)
                return (score_i is None,distance,self.project.by_id[i],i)
        else:
            def position(i):
                return self.project.by_id[i],i
        self._order = sorted(candidates,key=position)
        self._index = {i:j for j,i in enumerate(self._order)}
        self._key = key
        return self._order

    def step(self, direction, *, tomo=None, score=None, cutoff=None, pending_only=False, eligible_tomos=None):
        if direction not in (-1,1):
            raise ValueError("Direction must be +1 or -1.")
        order = self._ordered(tomo,score,cutoff,eligible_tomos)
        n = len(order)
        if not n:
            return None
        pos = self._index.get(self.current,-1 if direction==1 else 0)
        for _ in range(n):
            pos = (pos+direction)%n
            i = order[pos]
            if i in self.project.rows and (not pending_only or i not in self.marks):
                self.current = i
                return i
        return None

    def position(self, i=None):
        i = self.current if i is None else i
        pos = self._index.get(i)
        return (None if pos is None else pos+1,len(self._order))

    def mark(self,i,label):
        if label is not None:
            if not isinstance(label,str) or label.lower() not in LABELS:
                raise ValueError("Review status must be keep, reject, unsure, or cleared.")
            label = label.lower()
        if i not in self.project.rows:
            return False
        if label is None:
            return self.marks.pop(i,None) is not None
        if self.marks.get(i) == label:
            return False
        self.marks[i] = label
        return True

    def counts(self,tomo=None):
        if tomo is None:
            ids = self.project.rows
        else:
            ids = self.project.groups.get(tomo,())
        counts = Counter(mark for i,mark in self.marks.items() if i in ids)
        return {**{k:counts[k] for k in LABELS},"pending":len(ids)-sum(counts.values()),"total":len(ids)}

    def rejected(self,tomo=None):
        return sorted(i for i,mark in self.marks.items() if mark==REJECT and i in self.project.rows
                      and (tomo is None or self.project.by_id[i]==tomo))

    def export(self):
        return {str(i):mark for i,mark in self.marks.items() if i in self.project.rows}

    def restore(self,mapping):
        if not isinstance(mapping,dict):
            raise ValueError("Review marks must be a mapping.")
        marks = {}
        for strid,mark in mapping.items():
            try:
                i = int(strid)
            except (ValueError,TypeError) as exc:
                raise ValueError("Invalid review particle ID.") from exc
            if (not isinstance(strid,(str,int)) or isinstance(strid,bool) or i<0
                    or not isinstance(mark,str) or mark not in LABELS):
                raise ValueError("Invalid review mark.")
            if i in self.project.rows:
                marks[i] = mark
        self.marks = marks
        self.current = None


def math_metric(score,cutoff):
    if score is None:
        return 0.
    return -score if cutoff is None else abs(score-cutoff)


class ReviewPanel(ttk.Frame):
    """Embeddable queue controls. Navigation and STAR mutations stay in App."""

    def __init__(self,parent,*,on_step,on_mark,on_remove_rejected,on_change=None):
        super().__init__(parent,style="Card.TFrame",padding=(8,5))
        self.on_change = on_change
        self.scope = tk.StringVar(value=CURRENT_TOMO)
        self.score = tk.StringVar(value=NO_SCORE)
        self.cutoff = tk.StringVar(value="")
        self.pending_only = tk.BooleanVar(value=True)
        self.advance = tk.BooleanVar(value=True)
        self.summary_text = tk.StringVar(value="Use Next to start; marks do not change the STAR.")
        self._restoring = False
        settings = ttk.Frame(self,style="Card.TFrame")
        settings.pack(fill="x",pady=(0,4))
        ttk.Label(settings,text="REVIEW",style="CardEyebrow.TLabel").pack(side="left",padx=(0,6))
        scope = ttk.Combobox(settings,textvariable=self.scope,state="readonly",
                            values=(CURRENT_TOMO,ALL_TOMOS),width=17)
        scope.pack(side="left",padx=(0,3))
        self.score_box = ttk.Combobox(settings,textvariable=self.score,state="readonly",values=(NO_SCORE,),width=20)
        self.score_box.pack(side="left",padx=(0,5))
        ttk.Label(settings,text="Cutoff",style="CardDim.TLabel").pack(side="left",padx=(0,2))
        cutoff_entry = ttk.Entry(settings,textvariable=self.cutoff,width=8)
        cutoff_entry.pack(side="left",padx=(0,5))
        ttk.Checkbutton(settings,text="Pending only",variable=self.pending_only).pack(side="left")
        actions = ttk.Frame(self,style="Card.TFrame")
        actions.pack(fill="x")
        ttk.Button(actions,text="Prev",style="Small.TButton",command=lambda:on_step(-1)).pack(side="left",padx=(0,3))
        ttk.Button(actions,text="Next",style="Small.TButton",command=lambda:on_step(1)).pack(side="left",padx=(0,8))
        for label in LABELS:
            ttk.Button(actions,text=label.title(),style="Small.TButton",
                       command=lambda k=label:on_mark(k)).pack(side="left",padx=(0,3))
        ttk.Button(actions,text="Clear mark",style="Small.TButton",command=lambda:on_mark(None)).pack(side="left")
        ttk.Button(actions,text="Remove rejected...",style="Small.TButton",
                   command=on_remove_rejected).pack(side="right")
        status = ttk.Frame(self,style="Card.TFrame")
        status.pack(fill="x",pady=(3,0))
        ttk.Checkbutton(status,text="Advance after marking",variable=self.advance).pack(side="right",padx=(8,0))
        self.summary_label = ttk.Label(status,textvariable=self.summary_text,style="CardDim.TLabel")
        self.summary_label.pack(side="left",fill="x",expand=True)
        self.summary_label.bind("<Configure>",lambda e:self.summary_label.configure(wraplength=max(e.width,320)))
        for var in (self.scope,self.score,self.cutoff,self.pending_only,self.advance):
            var.trace_add("write",self._notify)

    def _notify(self,*_):
        if not self._restoring and self.on_change is not None:
            self.on_change()

    def set_score_columns(self,names):
        values = (NO_SCORE,*names)
        self.score_box.configure(values=values)
        if self.score.get() not in values:
            self.score.set(NO_SCORE)

    def set_summary(self,text):
        self.summary_text.set(text)

    def settings(self):
        return {"scope":self.scope.get(),"score":self.score.get(),"cutoff":self.cutoff.get(),
                "pending_only":self.pending_only.get(),"advance":self.advance.get()}

    def restore(self,settings):
        if not isinstance(settings,dict):
            return
        self._restoring = True
        try:
            scope = settings.get("scope")
            self.scope.set(scope if scope in (CURRENT_TOMO,ALL_TOMOS) else CURRENT_TOMO)
            score = settings.get("score")
            self.score.set(score if score in self.score_box["values"] else NO_SCORE)
            cutoff = settings.get("cutoff")
            self.cutoff.set(str(cutoff) if isinstance(cutoff,(str,int,float)) else "")
            self.pending_only.set(settings.get("pending_only") is not False)
            self.advance.set(settings.get("advance") is not False)
        finally:
            self._restoring = False

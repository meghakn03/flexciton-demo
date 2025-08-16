"""A single-file Streamlit app that builds a simplified semiconductor fab scheduler.

What it shows (MVP):
- Domain model: jobs → ordered operations → eligible machines
- Heuristic list scheduling (Shortest Processing Time + Earliest Machine Availability)
- Gantt chart visualization
- Basic KPIs (makespan, utilization, lateness if due dates provided)
- Simple disruption simulation (random breakdowns) to re-schedule

How to run locally:
- Python 3.10+
- pip install streamlit pandas numpy plotly pydantic
- streamlit run app.py  (rename this file to app.py)

Notes:
- This is intentionally compact so you can demo quickly. 
- Hooks are left for a MILP/CP-SAT exact model as a follow-up iteration.
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from pydantic import BaseModel, Field, validator

# -----------------------------
# Data Models
# -----------------------------
class Operation(BaseModel):
    id: str
    job_id: str
    index: int  # order within job (0..n-1)
    name: str
    duration: float  # processing time in minutes
    eligible_machines: List[str] = Field(default_factory=list)
    due_date: Optional[float] = None  # optional job due date in minutes (global horizon)

class Job(BaseModel):
    id: str
    name: str
    ops: List[Operation]

    @validator("ops")
    def validate_ops(cls, v):
        idxs = [op.index for op in v]
        assert idxs == list(range(len(v))), "Operation indices must be 0..n-1 in order"
        return v

class Machine(BaseModel):
    id: str
    name: str

class FabInstance(BaseModel):
    machines: List[Machine]
    jobs: List[Job]

    def all_operations(self) -> List[Operation]:
        return [op for job in self.jobs for op in job.ops]

# -----------------------------
# Sample Instance (Semicon-flavored)
# -----------------------------

def sample_instance() -> FabInstance:
    machines = [
        Machine(id="M_LITHO_1", name="Litho #1"),
        Machine(id="M_LITHO_2", name="Litho #2"),
        Machine(id="M_ETCH_1", name="Etch #1"),
        Machine(id="M_ETCH_2", name="Etch #2"),
        Machine(id="M_IMPLANT_1", name="Implant #1"),
        Machine(id="M_TEST_1", name="Test #1"),
    ]

    def op(job, idx, name, dur, eligible):
        return Operation(
            id=f"{job}-{idx}", job_id=job, index=idx, name=name,
            duration=dur, eligible_machines=eligible,
        )

    jobs = []
    # Three small wafer lots with typical flow: Litho → Etch → Implant → Test
    jobs.append(Job(
        id="J1", name="Lot A",
        ops=[
            op("J1",0,"Photolithography", 50,["M_LITHO_1","M_LITHO_2"]),
            op("J1",1,"Etching",         40,["M_ETCH_1","M_ETCH_2"]),
            op("J1",2,"Ion Implant",     60,["M_IMPLANT_1"]),
            op("J1",3,"Electrical Test", 30,["M_TEST_1"]),
        ],
    ))

    jobs.append(Job(
        id="J2", name="Lot B",
        ops=[
            op("J2",0,"Photolithography", 45,["M_LITHO_1","M_LITHO_2"]),
            op("J2",1,"Etching",         70,["M_ETCH_1","M_ETCH_2"]),
            op("J2",2,"Ion Implant",     55,["M_IMPLANT_1"]),
            op("J2",3,"Electrical Test", 35,["M_TEST_1"]),
        ],
    ))

    jobs.append(Job(
        id="J3", name="Lot C",
        ops=[
            op("J3",0,"Photolithography", 65,["M_LITHO_1","M_LITHO_2"]),
            op("J3",1,"Etching",         30,["M_ETCH_1","M_ETCH_2"]),
            op("J3",2,"Ion Implant",     80,["M_IMPLANT_1"]),
            op("J3",3,"Electrical Test", 40,["M_TEST_1"]),
        ],
    ))

    return FabInstance(machines=machines, jobs=jobs)

# -----------------------------
# Heuristic Scheduler (List Scheduling)
# -----------------------------
@dataclass
class ScheduleItem:
    op_id: str
    job_id: str
    op_name: str
    machine_id: str
    start: float
    end: float

@dataclass
class MachineTimeline:
    machine_id: str
    time: float = 0.0
    # list of (start,end)
    busy_intervals: List[Tuple[float,float]] = field(default_factory=list)

class HeuristicScheduler:
    def __init__(self, instance: FabInstance, rule: str = "SPT"):
        self.instance = instance
        self.rule = rule  # SPT (shortest processing time) or LPT

    def schedule(self) -> List[ScheduleItem]:
        jobs = self.instance.jobs
        machines = {m.id: MachineTimeline(m.id) for m in self.instance.machines}

        # Ready queue holds next operation of each job that is ready
        ready: List[Operation] = [job.ops[0] for job in jobs]
        completed: Dict[str, int] = {job.id: -1 for job in jobs}
        finish_time_of_op: Dict[str, float] = {}
        plan: List[ScheduleItem] = []

        while ready:
            # Order by rule
            if self.rule == "SPT":
                ready.sort(key=lambda o: o.duration)
            elif self.rule == "LPT":
                ready.sort(key=lambda o: -o.duration)

            op = ready.pop(0)

            # Find earliest feasible machine among eligible
            best_machine = None
            best_start = None
            best_end = None
            for mid in op.eligible_machines:
                mt = machines[mid]
                # earliest start is when machine is free AND predecessor (if any) is done
                pred_end = 0.0
                if op.index > 0:
                    prev = f"{op.job_id}-{op.index-1}"
                    pred_end = finish_time_of_op[prev]
                est = max(mt.time, pred_end)
                eft = est + op.duration
                if best_end is None or eft < best_end:
                    best_machine, best_start, best_end = mid, est, eft

            # Commit assignment
            assert best_machine is not None
            mt = machines[best_machine]
            mt.time = best_end
            mt.busy_intervals.append((best_start,best_end))

            item = ScheduleItem(
                op_id=op.id,
                job_id=op.job_id,
                op_name=op.name,
                machine_id=best_machine,
                start=best_start,
                end=best_end,
            )
            plan.append(item)
            finish_time_of_op[op.id] = best_end

            # Push next op of the job if exists
            job = next(j for j in jobs if j.id == op.job_id)
            if op.index + 1 < len(job.ops):
                ready.append(job.ops[op.index + 1])

        return plan

# -----------------------------
# KPIs & Visualization
# -----------------------------

def plan_to_dataframe(plan: List[ScheduleItem], instance: FabInstance) -> pd.DataFrame:
    rows = []
    for it in plan:
        rows.append({
            "Job": it.job_id,
            "Operation": it.op_name,
            "OpID": it.op_id,
            "Machine": it.machine_id,
            "Start": it.start,
            "End": it.end,
            "Duration": it.end - it.start,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Makespan"] = df["End"].max()
    return df


def kpis(df: pd.DataFrame, instance: FabInstance) -> Dict[str, float]:
    if df.empty:
        return {}
    makespan = float(df["End"].max())
    # Utilization per machine
    util = {}
    for m in [m.id for m in instance.machines]:
        mbusy = df[df["Machine"] == m]["Duration"].sum()
        util[m] = float(mbusy / makespan) if makespan > 0 else 0.0
    avg_util = float(np.mean(list(util.values()))) if util else 0.0
    return {"Makespan": makespan, "Avg Utilization": avg_util}


def gantt(df: pd.DataFrame):
    if df.empty:
        return st.info("No schedule yet.")
    fig = px.timeline(
        df,
        x_start="Start",
        x_end="End",
        y="Machine",
        color="Job",
        hover_data=["Operation","Duration","OpID"],
    )
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Disruption Simulation (simple)
# -----------------------------

def apply_random_breakdowns(instance: FabInstance, seed: int, prob: float = 0.2, max_delay: float = 20.0) -> FabInstance:
    rnd = random.Random(seed)
    # Clone with delayed durations randomly
    jobs = []
    for job in instance.jobs:
        new_ops = []
        for op in job.ops:
            dur = op.duration
            if rnd.random() < prob:
                dur += rnd.uniform(5.0, max_delay)
            new_ops.append(Operation(**{**op.dict(), "duration": dur}))
        jobs.append(Job(id=job.id, name=job.name, ops=new_ops))
    return FabInstance(machines=instance.machines, jobs=jobs)

# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(page_title="Mini Fab Scheduler", layout="wide")

st.title("🧪 Mini Semiconductor Fab Scheduler — Heuristic MVP")

with st.sidebar:
    st.header("Setup")
    demo = st.selectbox("Scenario", ["Sample Instance"], index=0)
    rule = st.selectbox("Dispatch Rule", ["SPT","LPT"], index=0, help="Shortest/Longest Processing Time first")
    simulate = st.checkbox("Simulate random breakdowns", value=False)
    seed = st.number_input("Simulation seed", value=42, step=1)
    prob = st.slider("Breakdown probability per op", 0.0, 1.0, 0.2, 0.05)
    max_delay = st.slider("Max extra delay (min)", 0.0, 60.0, 20.0, 1.0)

# Load instance
instance = sample_instance()

if simulate:
    instance_sim = apply_random_breakdowns(instance, seed=int(seed), prob=float(prob), max_delay=float(max_delay))
    st.caption("Simulated delays applied to operation durations (stochastic).")
    inst = instance_sim
else:
    inst = instance

# Run heuristic
scheduler = HeuristicScheduler(inst, rule=rule)
plan = scheduler.schedule()

df = plan_to_dataframe(plan, inst)

col1, col2 = st.columns([2,1])
with col1:
    st.subheader("Schedule Gantt")
    gantt(df,)
with col2:
    st.subheader("KPIs")
    k = kpis(df, inst)
    if k:
        st.metric("Makespan (min)", f"{k['Makespan']:.1f}")
        st.metric("Avg Utilization", f"{100*k['Avg Utilization']:.1f}%")

st.subheader("Detailed Schedule Table")
st.dataframe(df.sort_values(["Machine","Start"]).reset_index(drop=True))

# -----------------------------
# Roadmap / Notes (for interviewer walkthrough)
# -----------------------------
with st.expander("Roadmap: Exact model & benchmarking"):
    st.markdown(
        """
        **Next steps to align with Flexciton's stack:**
        1. **Exact model (CP-SAT / MILP)**: add a flexible job shop formulation with alternative machines using OR-Tools CP-SAT (free) or an MILP solver (Gurobi/CPLEX) to compare against the heuristic.
        2. **Discrete Event Simulation**: drive a DES engine from the schedule to simulate WIP evolution, buffer constraints, and tool downtime; feed back to re-optimise.
        3. **Benchmarking harness**: generate random instances or load public FJSP benchmarks; measure makespan, tardiness, runtime; plot Pareto fronts.
        4. **SaaS-friendly design**: separate model/solver from API; containerise; add 
           a small REST layer (FastAPI) so the scheduler can be used as a service.
        5. **Analytics**: add per-tool utilisation histograms, critical path view, and sensitivity to breakdowns.
        """
    )

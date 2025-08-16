A single-file Streamlit app that builds a simplified semiconductor fab scheduler.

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

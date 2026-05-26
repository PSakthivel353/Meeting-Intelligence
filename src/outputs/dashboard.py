# src/outputs/dashboard.py
"""
Streamlit dashboard for the Meeting Intelligence Layer.

Run with:  streamlit run src/outputs/dashboard.py

Pages:
  - Overview: open/resolved commitment counts, per-person chart
  - Open Items: filterable table of all open commitments
  - History: all meetings processed and their commitments
  - Pre-meeting Brief: generate + optionally post to Slack
"""

import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime

from src.graph.store import GraphStore
from src.outputs.slack_notifier import post_pre_meeting_brief
from src.utils.config import CONFIG

st.set_page_config(
    page_title="Meeting Intelligence",
    page_icon="📋",
    layout="wide",
)

# ------------------------------------------------------------------ #
# Load graph (cached so it doesn't reload on every interaction)       #
# ------------------------------------------------------------------ #

@st.cache_resource
def get_store() -> GraphStore:
    return GraphStore()


store = get_store()

# ------------------------------------------------------------------ #
# Sidebar navigation                                                   #
# ------------------------------------------------------------------ #

st.sidebar.title("📋 Meeting Intel")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Open Items", "History", "Pre-meeting Brief"],
)
st.sidebar.divider()
st.sidebar.caption(f"Graph backend: {CONFIG['graph']['backend']}")

# ------------------------------------------------------------------ #
# Shared data                                                          #
# ------------------------------------------------------------------ #

all_commitments = store.get_all_commitments()
open_commitments = store.get_open_commitments()
person_summary = store.get_person_summary()

# ------------------------------------------------------------------ #
# Page: Overview                                                       #
# ------------------------------------------------------------------ #

if page == "Overview":
    st.title("Meeting Intelligence Overview")

    total = len(all_commitments)
    open_count = len(open_commitments)
    resolved_count = sum(1 for c in all_commitments if c.get("status") == "resolved")
    resolution_rate = (resolved_count / total * 100) if total > 0 else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Commitments", total)
    col2.metric("Open", open_count, delta=f"-{resolved_count} resolved" if resolved_count else None)
    col3.metric("Resolved", resolved_count)
    col4.metric("Resolution Rate", f"{resolution_rate:.0f}%")

    st.divider()

    if person_summary:
        # Per-person bar chart
        df_people = pd.DataFrame([
            {"Person": name, "Open": data["open"], "Resolved": data["resolved"]}
            for name, data in person_summary.items()
        ])
        fig = px.bar(
            df_people,
            x="Person",
            y=["Open", "Resolved"],
            title="Commitments per Person",
            barmode="stack",
            color_discrete_map={"Open": "#ef4444", "Resolved": "#22c55e"},
        )
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No commitments in graph yet. Process a meeting with `python main.py --audio <file>`.")

# ------------------------------------------------------------------ #
# Page: Open Items                                                     #
# ------------------------------------------------------------------ #

elif page == "Open Items":
    st.title("Open Commitments")

    if not open_commitments:
        st.success("🎉 No open commitments! All caught up.")
    else:
        # Filter controls
        owners = sorted(set(c["owner"] for c in open_commitments))
        selected_owner = st.selectbox("Filter by owner", ["All"] + owners)

        filtered = open_commitments
        if selected_owner != "All":
            filtered = [c for c in open_commitments if c["owner"] == selected_owner]

        st.caption(f"Showing {len(filtered)} open commitments")

        for c in filtered:
            with st.expander(f"**{c['owner']}** — {c['text'][:80]}{'…' if len(c['text']) > 80 else ''}"):
                col1, col2, col3 = st.columns(3)
                col1.write(f"**Owner:** {c['owner']}")
                col2.write(f"**Deadline:** {c.get('deadline') or 'Not specified'}")
                col3.write(f"**Confidence:** {c.get('confidence', 0):.0%}")
                st.write(f"**Full text:** {c['text']}")
                st.write(f"**Meeting ID:** `{c.get('meeting_id', 'N/A')}`")
                st.write(f"**Commitment ID:** `{c['id']}`")

                if st.button(f"Mark resolved ✅", key=f"resolve_{c['id']}"):
                    store.mark_resolved(c["id"], "manual")
                    store.save()
                    st.success("Marked as resolved!")
                    st.rerun()

# ------------------------------------------------------------------ #
# Page: History                                                        #
# ------------------------------------------------------------------ #

elif page == "History":
    st.title("Commitment History")

    if not all_commitments:
        st.info("No commitments recorded yet.")
    else:
        df = pd.DataFrame([
            {
                "ID": c["id"],
                "Owner": c["owner"],
                "Commitment": c["text"][:70] + ("…" if len(c["text"]) > 70 else ""),
                "Deadline": c.get("deadline") or "—",
                "Confidence": f"{c.get('confidence', 0):.0%}",
                "Status": c.get("status", "open").capitalize(),
                "Meeting": c.get("meeting_id", "N/A"),
            }
            for c in all_commitments
        ])

        # Color code status
        status_filter = st.selectbox("Filter by status", ["All", "Open", "Resolved", "Dropped"])
        if status_filter != "All":
            df = df[df["Status"] == status_filter]

        st.dataframe(df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ #
# Page: Pre-meeting Brief                                             #
# ------------------------------------------------------------------ #

elif page == "Pre-meeting Brief":
    st.title("Pre-meeting Briefing")
    st.write("Generate a list of open commitments to review before your next meeting.")

    meeting_title = st.text_input("Upcoming meeting title", placeholder="Weekly sync / Product review...")
    owner_filter = st.text_input("Filter by person (optional)", placeholder="Leave blank for all")

    filtered_open = store.get_open_commitments(owner=owner_filter if owner_filter else None)

    st.divider()

    if not filtered_open:
        st.success("✨ No open commitments. All clear!")
    else:
        st.warning(f"**{len(filtered_open)} open items** to address in this meeting:")
        for c in filtered_open:
            deadline_str = f" _(due: {c['deadline']})_" if c.get("deadline") else ""
            st.markdown(f"- **{c['owner']}**: {c['text']}{deadline_str}")

    st.divider()

    if st.button("📤 Post to Slack", disabled=not CONFIG["slack"]["enabled"]):
        if not meeting_title:
            st.error("Please enter a meeting title first.")
        else:
            success = post_pre_meeting_brief(
                upcoming_meeting_title=meeting_title,
                store=store,
                owner_filter=owner_filter if owner_filter else None,
            )
            if success:
                st.success("Brief posted to Slack!")
            else:
                st.error("Slack post failed. Check your webhook URL in config/settings.yaml.")

    if not CONFIG["slack"]["enabled"]:
        st.caption("Enable Slack in config/settings.yaml to post briefings.")

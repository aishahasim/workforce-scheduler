"""
Seed script — populates the database with realistic sample data for demos.
Run with: python scripts/seed_data.py

Creates:
- 12 employees across 2 roles (engineer, analyst) with demographic attributes
- 21 shifts over a week (morning/afternoon/night for each day)
- 1 sample schedule request with natural-language constraints
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.core.database import AsyncSessionLocal, create_tables
from app.models.models import Employee, Shift


EMPLOYEES = [
    # Engineers
    {"name": "Alex Chen", "employee_code": "ENG001", "role": "engineer", "department": "infrastructure",
     "gender": "M", "age_group": "25-34", "preferred_shifts": ["morning"], "max_hours_per_week": 40},
    {"name": "Priya Sharma", "employee_code": "ENG002", "role": "engineer", "department": "infrastructure",
     "gender": "F", "age_group": "25-34", "preferred_shifts": ["morning"], "max_hours_per_week": 40},
    {"name": "Jordan Lee", "employee_code": "ENG003", "role": "engineer", "department": "infrastructure",
     "gender": "NB", "age_group": "35-44", "preferred_shifts": ["afternoon"], "max_hours_per_week": 40},
    {"name": "Maria Santos", "employee_code": "ENG004", "role": "engineer", "department": "platform",
     "gender": "F", "age_group": "35-44", "preferred_shifts": ["morning"], "max_hours_per_week": 32},
    {"name": "David Kim", "employee_code": "ENG005", "role": "engineer", "department": "platform",
     "gender": "M", "age_group": "25-34", "preferred_shifts": ["night"], "max_hours_per_week": 40},
    {"name": "Fatima Al-Hassan", "employee_code": "ENG006", "role": "engineer", "department": "infrastructure",
     "gender": "F", "age_group": "25-34", "preferred_shifts": ["afternoon"], "max_hours_per_week": 40},
    # Analysts
    {"name": "Sam Nguyen", "employee_code": "ANL001", "role": "analyst", "department": "data",
     "gender": "M", "age_group": "25-34", "preferred_shifts": ["morning"], "max_hours_per_week": 40},
    {"name": "Aisha Patel", "employee_code": "ANL002", "role": "analyst", "department": "data",
     "gender": "F", "age_group": "45-54", "preferred_shifts": ["morning"], "max_hours_per_week": 40},
    {"name": "Chris Okonkwo", "employee_code": "ANL003", "role": "analyst", "department": "data",
     "gender": "M", "age_group": "35-44", "preferred_shifts": ["afternoon"], "max_hours_per_week": 40},
    {"name": "Yuki Tanaka", "employee_code": "ANL004", "role": "analyst", "department": "reporting",
     "gender": "F", "age_group": "25-34", "preferred_shifts": ["morning"], "max_hours_per_week": 32},
    {"name": "Marcus Johnson", "employee_code": "ANL005", "role": "analyst", "department": "reporting",
     "gender": "M", "age_group": "55+", "preferred_shifts": ["morning"], "max_hours_per_week": 40},
    {"name": "Lena Mueller", "employee_code": "ANL006", "role": "analyst", "department": "data",
     "gender": "F", "age_group": "35-44", "preferred_shifts": ["afternoon"], "max_hours_per_week": 40},
]


def make_shifts():
    """Generate 3 shifts/day for 7 days."""
    from datetime import date, timedelta
    shifts = []
    start = date(2024, 2, 5)  # Monday

    for day_offset in range(7):
        d = (start + timedelta(days=day_offset)).isoformat()
        day_name = (start + timedelta(days=day_offset)).strftime("%a")
        is_weekend = day_offset >= 5

        for role in ("engineer", "analyst"):
            role_short = "ENG" if role == "engineer" else "ANL"
            headcount = 1

            shifts.append({
                "name": f"{day_name} Morning — {role_short}",
                "shift_type": "morning",
                "date": d,
                "start_time": "08:00",
                "end_time": "16:00",
                "duration_hours": 8.0,
                "required_role": role,
                "required_headcount": headcount,
                "desirability_score": 0.6 if is_weekend else 0.9,
            })
            shifts.append({
                "name": f"{day_name} Afternoon — {role_short}",
                "shift_type": "afternoon",
                "date": d,
                "start_time": "14:00",
                "end_time": "22:00",
                "duration_hours": 8.0,
                "required_role": role,
                "required_headcount": headcount,
                "desirability_score": 0.5 if is_weekend else 0.7,
            })
            shifts.append({
                "name": f"{day_name} Night — {role_short}",
                "shift_type": "night",
                "date": d,
                "start_time": "22:00",
                "end_time": "06:00",
                "duration_hours": 8.0,
                "required_role": role,
                "required_headcount": headcount,
                "desirability_score": 0.2 if is_weekend else 0.3,
            })

    return shifts


async def seed():
    print("Creating tables…")
    await create_tables()

    async with AsyncSessionLocal() as session:
        # Check if already seeded
        from sqlalchemy import select, func
        count = (await session.execute(select(func.count(Employee.id)))).scalar()
        if count and count > 0:
            print(f"Database already has {count} employees. Skipping seed.")
            return

        print("Seeding employees…")
        for emp_data in EMPLOYEES:
            emp = Employee(**emp_data)
            session.add(emp)

        print("Seeding shifts…")
        for shift_data in make_shifts():
            shift = Shift(**shift_data)
            session.add(shift)

        await session.commit()
        print(f"✓ Seeded {len(EMPLOYEES)} employees and {len(make_shifts())} shifts")
        print("\nSample schedule request to try:")
        print("""
POST /api/v1/schedules
{
  "name": "Week of Feb 5 2024",
  "period_start": "2024-02-05",
  "period_end": "2024-02-11",
  "constraint_texts": [
    "Engineers cannot work two consecutive night shifts",
    "Every employee must have at least 11 hours rest between shifts",
    "Night shifts should be distributed equally across all genders",
    "Part-time employees (max 32 hours) cannot exceed 4 shifts per week"
  ]
}
        """)


if __name__ == "__main__":
    asyncio.run(seed())

from pathlib import Path
import pandas as pd

from fastapi import APIRouter, HTTPException

router = APIRouter()

BASE_DIR = Path(__file__).resolve().parents[1]

SUMMARY_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "business_impact_summary.csv"
)

GATEWAY_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "business_impact_by_gateway.csv"
)


@router.get("/business-impact/summary")
def get_business_impact_summary():

    if not SUMMARY_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Business impact summary not found. Run business_impact_analyzer.py first."
        )

    df = pd.read_csv(SUMMARY_FILE)

    records = (
        df.astype(object)
        .where(pd.notna(df), None)
        .to_dict(orient="records")
    )

    return {
        "total_metrics": len(records),
        "business_impact": records
    }


@router.get("/business-impact/gateways")
def get_gateway_business_impact():

    if not GATEWAY_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Gateway impact report not found. Run business_impact_analyzer.py first."
        )

    df = pd.read_csv(GATEWAY_FILE)

    records = (
        df.astype(object)
        .where(pd.notna(df), None)
        .to_dict(orient="records")
    )

    return {
        "total_gateways": len(records),
        "gateways": records
    }

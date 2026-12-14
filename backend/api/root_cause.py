import pandas as pd
from fastapi import APIRouter, HTTPException
from src.root_cause_analyzer import (
    load_data,
    perform_root_cause_analysis,
)
router = APIRouter()
@router.get("/root-cause")
def get_root_cause_analysis():

    try:
        transactions, anomalies = load_data()
        report = perform_root_cause_analysis(
            transactions,
            anomalies
        )

        if report.empty:
            return {
                "total_findings": 0,
                "findings": []
            }

        records = (
            report.astype(object)
            .where(pd.notna(report), None)
            .to_dict(orient="records")
        )

        return {
            "total_findings": len(records),
            "findings": records
        }

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

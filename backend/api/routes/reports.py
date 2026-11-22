from fastapi import APIRouter
from fastapi.responses import JSONResponse
from backend.services.report_service import generate_operations_report

router = APIRouter(prefix="/reports", tags=["Operations Reports"])

@router.get("/operations")
def operations_report():
    """Generates the full executive operations and intervention report."""
    return generate_operations_report()

@router.get("/export")
def export_report():
    """Returns downloadable JSON export of the executive report."""
    report = generate_operations_report()
    return JSONResponse(
        content=report,
        headers={"Content-Disposition": "attachment; filename=operations_report.json"}
    )


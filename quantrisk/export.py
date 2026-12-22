"""Excel export of the scorecard."""

import io

import pandas as pd
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

PERCENT = {"Ann. return", "Ann. vol", "Max drawdown"}


def scorecard_xlsx(card, assumptions, returns=None):
    """Workbook bytes: scorecard, assumptions and, when given, daily returns.

    Daily returns can be turned back into prices, so leave them out of anything you publish.
    """
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        card.rename_axis("Ticker").to_excel(writer, sheet_name="Scorecard")
        pd.Series(assumptions, name="Value").rename_axis("Assumption").to_frame().to_excel(
            writer, sheet_name="Assumptions"
        )
        if returns is not None:
            returns.rename_axis("Date").to_excel(writer, sheet_name="Daily returns")

        sheet = writer.sheets["Scorecard"]
        for i, column in enumerate(card.columns, start=2):
            fmt = "0.0%" if column in PERCENT else "0" if "rank" in column else "0.00"
            for row in range(2, len(card) + 2):
                sheet.cell(row, i).number_format = fmt
        for sheet in writer.sheets.values():
            sheet.freeze_panes = "B2"
            for i in range(1, sheet.max_column + 1):
                sheet.column_dimensions[get_column_letter(i)].width = 16
                sheet.cell(1, i).font = Font(bold=True)
        writer.sheets["Assumptions"].column_dimensions["B"].width = 60
    return buffer.getvalue()

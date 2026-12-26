from app.data.thirteenf import parse_information_table, ticker_holders

_XML = """<?xml version="1.0"?>
<informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
  <infoTable>
    <nameOfIssuer>APPLE INC</nameOfIssuer>
    <cusip>037833100</cusip>
    <value>1000</value>
    <shrsOrPrnAmt><sshPrnamt>10</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
  </infoTable>
  <infoTable>
    <nameOfIssuer>APPLE INC</nameOfIssuer>
    <putCall>Call</putCall>
    <cusip>037833100</cusip>
    <value>50</value>
    <shrsOrPrnAmt><sshPrnamt>1</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
  </infoTable>
</informationTable>
"""


def test_information_table_skips_options() -> None:
    rows = parse_information_table(_XML)
    assert len(rows) == 1
    assert rows[0]["cusip"] == "037833100"
    assert rows[0]["shares"] == 10


def test_ticker_holders_counts_funds() -> None:
    book = {
        "report_date": "2026-09-30",
        "note": "note",
        "funds": [
            {
                "id": "1",
                "name": "Example Fund",
                "quarters": [
                    {
                        "report_date": "2026-09-30",
                        "filed": "2026-11-14",
                        "holdings": {"AAPL": {"symbol": "AAPL", "name": "Apple", "value": 100.0, "shares": 5.0}},
                    },
                    {
                        "report_date": "2026-06-30",
                        "filed": "2026-08-14",
                        "holdings": {"AAPL": {"symbol": "AAPL", "name": "Apple", "value": 80.0, "shares": 4.0}},
                    },
                ],
            }
        ],
    }
    payload = ticker_holders(book, "AAPL")
    assert payload["holders"][0]["action"] == "added"
    assert payload["holders"][0]["fund"] == "Example Fund"
    india = ticker_holders(book, "DIVISLAB.NS")
    assert india["us_symbol"] is None
    assert india["holders"] == []

from datetime import date

from bikecast import school

# Shape of an OpenHolidays API response, shortened.
PAYLOAD = [
    {"startDate": "2025-07-31", "endDate": "2025-09-13",
     "name": [{"language": "EN", "text": "Summer holidays"},
              {"language": "DE", "text": "Sommerferien"}]},
    {"startDate": "2025-06-10", "endDate": "2025-06-20",
     "name": [{"language": "DE", "text": "Pfingstferien"}]},
    {"startDate": "2025-06-10", "endDate": "2025-06-20",
     "name": [{"language": "DE", "text": "Pfingstferien"}]},
]


def test_parse_sorts_dedupes_and_keeps_german_name():
    df = school.parse(PAYLOAD)

    assert df["name"].tolist() == ["Pfingstferien", "Sommerferien"]
    assert df["start"].tolist() == [date(2025, 6, 10), date(2025, 7, 31)]


def test_holiday_days_cover_whole_periods():
    days = school.holiday_days(school.parse(PAYLOAD))

    assert len(days) == 11 + 45
    assert date(2025, 9, 13) in days
    assert date(2025, 9, 14) not in days

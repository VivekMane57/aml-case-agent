from src.agent.numeric_check import check_numbers

TXS = [
    {"timestamp": "2023-07-05 10:00:00", "amount": 100.0, "reason": None},
    {"timestamp": "2023-08-12 10:00:00", "amount": 250.5,
     "reason": "Cross-border fan pattern: 9 new counterparties in 30d"},
]


def test_correct_figures_pass():
    text = ("Two transfers totaling $350.50, from $100.00 to $250.50, "
            "between 2023-07-05 [1] and 2023-08-12 [2].")
    assert check_numbers(text, TXS) == []


def test_wrong_duration_is_caught():
    problems = check_numbers("The transactions were executed within a 30-day timeframe.", TXS)
    assert problems == ["says 30 days but the transactions span 38 days"]


def test_rule_lookback_is_not_a_duration_claim():
    assert check_numbers("There were 9 new counterparties within 30 days.", TXS) == []


def test_invented_amount_date_and_count_are_caught():
    text = "A total of 5 transactions, including $999.00 on 2023-09-01."
    assert len(check_numbers(text, TXS)) == 3


def test_velocity_rule_figure_is_not_a_case_count():
    assert check_numbers("A velocity spike with 6 transactions in 7d was noted.", TXS) == []
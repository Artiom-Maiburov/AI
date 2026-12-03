START = "q0"
ACCEPT = "q6"
SINK = "q⊥"

TRANSITIONS = {
    "q0": {"a": "q1"},
    "q1": {"b": "q2"},
    "q2": {"c": "q3"},
    "q3": {"d": "q4"},
    "q4": {"a": "q1", "e": "q5"},
    "q5": {"f": "q6"},
    "q6": {"e": "q5"},
    SINK: {},
}


def accepts(word: str) -> bool:
    """Проверяет принадлежность слова языку (abcd)^n(ef)^m."""
    state = START
    for char in word:
        state = TRANSITIONS[state].get(char, SINK)
    return state == ACCEPT


if __name__ == "__main__":
    word = input("Введите слово: ")
    if accepts(word):
        print("Слово принадлежит языку.")
    else:
        print("Слово не принадлежит языку.")

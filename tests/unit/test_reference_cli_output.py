from scripts.validate_reference import completion_text


def test_eog_decoration_is_separate_from_model_text():
    assert completion_text("Paris. [end of text]\n\n\n") == ("Paris.", True)


def test_length_stopped_text_and_content_spaces_survive():
    assert completion_text("  reply with spaces \n\n") == ("  reply with spaces ", False)


def test_interior_end_marker_is_model_content():
    assert completion_text("Quote [end of text] in the middle.\n") == ("Quote [end of text] in the middle.", False)

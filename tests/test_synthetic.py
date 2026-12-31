"""Level 3: synthetic panel, with the answer known by construction."""
import numpy as np
from City_Margins import forecaster as F
from City_Margins import reasons as R


def test_reasons_name_the_inputs_that_move_each_margin(signal, fitted):
    """Expectation: permits lead the employment margin and graduates the participation one, because the panel was built so.

    Eight quarters after the last one of the training; the pandemic is left out."""
    owner, lead = R.owners(signal.input_names), []
    for t in (47, 48, 49, 50):
        c, back = F.cases(signal, [t]), F.cases(signal, R.past_origins(signal, t))
        order = (np.arange(23)[:, None] + 23 * np.arange(len(back) // 23)).ravel()
        phi = R.explain(fitted, c, back[order], owner)["phi"]["mean"]
        lead.append(np.abs(phi[:, R.HISTORIES:]).argmax(1) + R.HISTORIES)
    lead, names = np.concatenate(lead), list(R.BLOCKS)
    assert np.mean(lead[:, 0] == names.index("permits")) > .6
    assert np.mean(lead[:, 1] == names.index("graduates")) > .6

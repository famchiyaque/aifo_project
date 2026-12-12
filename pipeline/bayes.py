"""Task 4: correct p_model with Bayes' rule."""


def compute_p_prior(p_model, sample_share, district_share):
    """Step 1: swap the prior of the model (sample share) for the district share."""
    infested = p_model / sample_share * district_share
    healthy = (1 - p_model) / (1 - sample_share) * (1 - district_share)
    return infested / (infested + healthy)


def compute_p(p_prior, bore_dust, sensitivity, specificity):
    """Step 2: sequential update with the bore-dust result.
    bore_dust: object Series with True (found), False (not found) or NaN (not checked)."""
    found = (sensitivity * p_prior) / (sensitivity * p_prior + (1 - specificity) * (1 - p_prior))
    no_dust = ((1 - sensitivity) * p_prior) / ((1 - sensitivity) * p_prior + specificity * (1 - p_prior))
    p = p_prior.copy()
    checked_found = bore_dust.eq(True)
    checked_none = bore_dust.eq(False)
    p[checked_found] = found[checked_found]
    p[checked_none] = no_dust[checked_none]
    return p


def add_corrected_probabilities(df, facts, sample_share):
    """Adds p_prior and p. df needs p_model and bore_dust (True / False / NaN)."""
    out = df.copy()
    out["p_prior"] = compute_p_prior(out["p_model"], sample_share, facts["district_share"])
    out["p"] = compute_p(out["p_prior"], out["bore_dust"],
                         facts["bore_dust"]["sensitivity"], facts["bore_dust"]["specificity"])
    return out

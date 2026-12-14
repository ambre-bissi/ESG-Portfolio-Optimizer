import numpy as np


def portfolio_esg(weights, esg_scores):
    return np.dot(weights, esg_scores)


def portfolio_return(weights, returns):
    return np.dot(weights, returns)


def portfolio_risk(weights, risks):
    return np.dot(weights, risks)


def portfolio_score(
    weights,
    esg_scores,
    returns,
    risks,
    alpha=0.5,
    beta=0.3,
    gamma=0.2
):
    esg = portfolio_esg(
        weights,
        esg_scores
    )

    ret = portfolio_return(
        weights,
        returns
    )

    risk = portfolio_risk(
        weights,
        risks
    )

    score = (
        alpha * esg
        + beta * ret
        - gamma * risk
    )

    return score


def objective_function(
    weights,
    esg_scores,
    returns,
    risks,
    alpha=0.5,
    beta=0.3,
    gamma=0.2
):
    return -portfolio_score(weights, esg_scores, returns, risks, alpha, beta, gamma)

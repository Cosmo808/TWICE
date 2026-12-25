import math


def confidence_features(confidence, prediction, prompt_tokens, entropy):
    a = math.log(max(1e-6, confidence) / max(1e-6, 1 - confidence))
    b = math.log(max(1.0, prediction))
    u = math.log(max(1, prompt_tokens))
    h = entropy
    return (a, b, u, a * a, a * b, b * b, h, h * h, h * a, h * b)


def calibrate(policy, confidence, prediction, prompt_tokens, entropy):
    fit = policy["confidence"]["calibration"]
    if not fit["heads"]:
        return confidence
    features = confidence_features(confidence, prediction, prompt_tokens, entropy)
    x = features[: fit["dimension"]]
    scores = []
    for weights, bias in fit["heads"]:
        logit = bias + sum(w * v for w, v in zip(weights, x, strict=True))
        scores.append(1 / (1 + math.exp(-max(-60, min(60, logit)))))
    return sum(scores) / len(scores)


def fit_calibration(training, validation):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    x, y = training
    vx, vy = validation
    center = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-8] = 1.0
    x = (x - center) / scale
    vx = (vx - center) / scale

    def fit(zeta):
        penalty = zeta / len(y)

        def objective(theta):
            w, bias = theta[:-1], theta[-1]
            logits = x @ w + bias
            loss = np.mean(np.logaddexp(0, logits) - y * logits) + penalty * (w @ w)
            error = expit(logits) - y
            grad = np.r_[x.T @ error / len(x) + 2 * penalty * w, error.mean()]
            return loss, grad

        result = minimize(
            objective,
            np.zeros(x.shape[1] + 1),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 1000, "maxls": 50, "gtol": 1e-4, "ftol": 64 * np.finfo(float).eps},
        )
        if not result.success:
            raise RuntimeError(result.message)
        w, bias = result.x[:-1], result.x[-1]
        logits = vx @ w + bias
        score = float(np.mean(np.logaddexp(0, logits) - vy * logits))
        threshold = float(np.quantile(expit(logits), 0.1))
        return score, {
            "dimension": x.shape[1],
            "heads": [[(w / scale).tolist(), float(bias - center @ (w / scale))]],
            "cuts": {"10": threshold},
            "zeta": zeta,
            "train_count": len(x),
            "validation_count": len(vx),
        }

    return min((fit(zeta) for zeta in (50.0, 5.0, 0.5)), key=lambda entry: entry[0])[1]

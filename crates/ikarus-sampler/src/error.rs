use std::fmt;

/// Errors returned by the sampler core.
#[derive(Debug, Clone, PartialEq)]
pub enum SamplingError {
    /// The logits slice is empty.
    EmptyLogits,
    /// A logit was NaN or interpreted as `+inf`.
    NonFiniteLogit { index: usize },
    /// All logits were `-inf`, so no token can be selected.
    NoFiniteLogits,
    /// A parameter is outside its documented domain or is not finite.
    InvalidParameter(&'static str),
    /// A history token is outside the vocabulary of the supplied logits.
    HistoryTokenOutOfRange { token: u32 },
    /// A pre-sampling logit transform failed.
    TransformFailed(String),
    /// The filter chain produced no candidates (should not happen; fail closed).
    EmptyDistribution,
}

impl fmt::Display for SamplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyLogits => write!(f, "logits are empty"),
            Self::NonFiniteLogit { index } => write!(f, "logit at index {index} is NaN or +inf"),
            Self::NoFiniteLogits => write!(f, "all logits are -inf"),
            Self::InvalidParameter(name) => write!(f, "invalid sampling parameter: {name}"),
            Self::HistoryTokenOutOfRange { token } => {
                write!(f, "history token {token} is outside the vocabulary")
            }
            Self::TransformFailed(message) => write!(f, "logit transform failed: {message}"),
            Self::EmptyDistribution => write!(f, "sampling filters produced no candidates"),
        }
    }
}

impl std::error::Error for SamplingError {}

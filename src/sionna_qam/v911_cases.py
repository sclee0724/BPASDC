"""Declare the fixed and SNR-specific QoS before any new measurements."""

COMMON_PROFILE = "P35_A79"
SNR_SPECIFIC = {10: "P31_A75", 15: "P34_A77", 20: COMMON_PROFILE}
PROFILES_BY_SNR = {
    snr: tuple(dict.fromkeys((COMMON_PROFILE, profile)))
    for snr, profile in SNR_SPECIFIC.items()
}

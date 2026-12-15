//! Wireless blocks: several antennas, fading channels, OFDM and MIMO detection.
//!
//! | Block | Does |
//! |---|---|
//! | `mimo_tx` | spreads the symbols over $n_{t}$ antennas: spatial multiplexing (one layer per antenna, power $1/n_{t}$ each) or Alamouti's code |
//! | `rayleigh` | flat Rayleigh or Rician fading, $n_{r} \times n_{t}$, constant over the trial or over coherence blocks, with exponential antenna correlation |
//! | `tdl` | a tapped delay line (EPA, EVA, ETU, ITU Pedestrian A and Vehicular A, exponential) with Doppler |
//! | `cdl` | a clustered delay line of 3GPP TR 38.901 (CDL-A to CDL-E) between uniform linear arrays, with the Doppler of a moving receiver |
//! | `ofdm_tx` | maps every antenna's symbols on a resource grid with pilots and modulates it |
//! | `ofdm_rx` | demodulates, estimates the channel (perfect, LS or LMMSE) and detects every resource element |
//! | `mimo_rx` | detects a single-carrier link over flat fading with the known channel |
//!
//! # Scales
//!
//! The OFDM modulator gives the samples the power $K/(L N)$ ($K$ active subcarriers,
//! IFFT of size $L N$), so that a resource element of unit energy spreads over
//! $L N / K$ samples: `ofdm_tx` sets the samples per symbol to $L N / K$ and the symbol
//! rate to the rate of the resource elements $K \Delta f$. The noise blocks then set the
//! SNR per resource element: `awgn` with `snr_db` gives $E_{s}/N_{0}$ on every data
//! resource element of unit energy, and the noise of every demodulated resource
//! element has the variance of the noise per sample. Spatial multiplexing divides the
//! power among the antennas, so that the SNR is the total transmitted energy per
//! resource element over the noise of one receive antenna.
//!
//! # Example
//!
//! ```yaml
//! link:
//!   - {type: source, constellation: 16-QAM, n_symbols: 4800}
//!   - {type: mimo_tx, n_tx: 2}
//!   - {type: ofdm_tx, n_fft: 256, n_subcarriers: 200, n_cp: 18, n_symbols: 14}
//!   - {type: tdl, profile: EPA, doppler_hz: 5, n_rx: 2}
//!   - {type: awgn, snr_db: $snr_db}
//!   - {type: ofdm_rx, estimation: lmmse, detector: mmse}
//! ```
//!
//! # References
//!
//! 1. S. M. Alamouti, "A simple transmit diversity technique for wireless
//!    communications," *IEEE J. Sel. Areas Commun.*, 16(8), 1451–1458, 1998.
//! 2. O. Edfors, M. Sandell, J.-J. van de Beek, S. K. Wilson and P. O. Börjesson, "OFDM
//!    channel estimation by singular value decomposition," *IEEE Trans. Commun.*,
//!    46(7), 931–939, 1998.
//! 3. 3GPP TS 36.101, *E-UTRA; User Equipment radio transmission and reception*,
//!    Annex B.2 (EPA, EVA, ETU).

use super::Extension;
use comnum_channel::multipath::Taps;
use comnum_math::linalg::CMat;

mod fading;
mod mimo;
mod ofdm;

use fading::{CdlBlock, CdlSpec, FlatFadingBlock, FlatFadingSpec, Rayleigh, RayleighSpec, TdlBlock, TdlSpec};
use mimo::{Detection, DetectorSpec, MimoRx, MimoTx, MimoTxSpec};
use ofdm::{OfdmRx, OfdmRxSpec, OfdmTx, OfdmTxSpec};

/// The channel of a trial, as a genie-aided receiver knows it.
#[derive(Clone, Debug)]
pub enum Csi {
    /// Flat fading: one matrix $n_{r} \times n_{t}$ per block of `coherence` samples.
    Flat {
        /// The matrices, block after block.
        h: Vec<CMat>,
        /// Samples per block.
        coherence: usize,
    },
    /// The taps of a tapped delay line.
    Taps(Taps),
}

impl Csi {
    /// The flat channel at sample `n`.
    fn flat(&self, n: usize) -> Option<&CMat> {
        match self {
            Csi::Flat { h, coherence } => h.get(n / (*coherence).max(1)).or_else(|| h.last()),
            Csi::Taps(_) => None,
        }
    }
}

pub use comnum_waveform::ofdm::link::OfdmFrame;

/// The blocks of this module: their documentation and their builders.
pub(super) fn blocks() -> Vec<Extension> {
    vec![
        builtin!(
            Waveform, "mimo_tx",
            "Spread the symbols over n_tx antennas: spatial multiplexing (power 1/n_tx per antenna) or Alamouti's code.",
            MimoTxSpec,
            needs [Samples],
            gives [],
            model r"Spatial multiplexing: symbol $i$ on antenna $i \bmod n_{t}$, scaled by $1/\sqrt{n_{t}}$
                so that the antennas together radiate the power of the input. Alamouti: two antennas
                send, over two channel uses (the columns),
                $$
                \frac{1}{\sqrt{2}} \begin{bmatrix} s_{1} & -s_{2}^{*} \\ s_{2} & s_{1}^{*} \end{bmatrix}.
                $$",
            |q, _, _| Ok(Box::new(MimoTx::new(&q)?)),
        ),
        builtin!(
            WirelessChannel,
            "rayleigh",
            "Flat fading y = H x on every antenna; records the channel for a genie-aided receiver.",
            RayleighSpec,
            needs[Samples],
            gives[Csi],
            model r"$$
                y_{k} = H_{\lfloor k / L_{c} \rfloor}\, x_{k}, \qquad
                H = \sqrt{\tfrac{K}{K+1}}\, H_{\mathrm{LOS}} + \sqrt{\tfrac{1}{K+1}}\, L_{r}\, G\, L_{t}^{T},
                \qquad \mathbb{E}|h_{ij}|^{2} = 1,
                $$
                an $n_{r} \times n_{t}$ matrix constant over $L_{c}$ samples (coherence_samples; the
                whole trial by default), $G$ of i.i.d. $\mathcal{CN}(0, 1)$ entries, $L_{r}$ and $L_{t}$
                the Cholesky factors of the exponential correlation matrices of the arrays, $K$ the
                Rician factor and $H_{\mathrm{LOS}}$ the all-ones matrix. The noise comes from the next
                block, on the transmitted power summed over the antennas.",
            |q, _, _| Ok(Box::new(Rayleigh { p: q })),
        ),
        builtin!(
            WirelessChannel,
            "flat_fading",
            "Flat fading of every stream by its own gain, Rayleigh, Rice, Nakagami-m or Hoyt; records the gains for a genie-aided receiver.",
            FlatFadingSpec,
            needs[Samples],
            gives[Csi],
            model r"$$
                y_{k} = g_{\lfloor k / L_{c} \rfloor}\, x_{k}, \qquad \mathbb{E}|g|^{2} = 1,
                $$
                one gain per stream, constant over $L_{c}$ samples (coherence_samples; the whole trial
                by default): Rayleigh $g \sim \mathcal{CN}(0, 1)$; Rice of factor $K$, a line of sight
                $\sqrt{K/(1+K)}$ plus $\mathcal{CN}(0, 1/(1+K))$; Nakagami-m, $|g|^{2} \sim \Gamma(m)/m$
                with a uniform phase; Hoyt, a Gaussian of variance $1/(1+q^{2})$ on the real axis and
                $q^{2}/(1+q^{2})$ on the imaginary one.",
            |q, _, _| Ok(Box::new(FlatFadingBlock::new(&q)?)),
        ),
        builtin!(
            WirelessChannel,
            "tdl",
            "Tapped-delay-line multipath fading with Clarke/Jakes Doppler; records the taps for a genie-aided receiver.",
            TdlSpec,
            needs[Samples],
            gives[Csi],
            model r"$$
                y[n] = \sum_{l} h_{l}[n]\, x[n - d_{l}], \qquad
                \mathbb{E}\!\left[h_{l}[n]\, h_{l}^{*}[n+m]\right] = p_{l}\, J_{0}(2\pi f_{D} m / f_{s}),
                $$
                Rayleigh taps of the power-delay profile (powers $p_{l}$ normalised to a unit sum,
                delays rounded to the sampling grid), each a sum of sinusoids with the Clarke/Jakes
                spectrum of maximum Doppler shift $f_{D}$ (Zheng & Xiao 2003); the first tap of TDL-D
                and TDL-E carries a specular component of Doppler shift $0.7 f_{D}$ (TR 38.901,
                Section 7.7.2). With several antennas every tap is a matrix of independent processes.",
            |q, _, _| Ok(Box::new(TdlBlock::new(&q)?)),
        ),
        builtin!(
            WirelessChannel,
            "cdl",
            "Clustered delay line of 3GPP TR 38.901 between uniform linear arrays (one tap per cluster, random ray phases and coupling); records the taps for a genie-aided receiver.",
            CdlSpec,
            needs[Samples],
            gives[Csi],
            model r"$$
                y_{u}[n] = \sum_{c} \sum_{s} h_{u, s, c}(n / f_{s})\, x_{s}[n - d_{c}],
                $$
                a tapped delay line with one tap per cluster $c$ of the profile at its delay scaled by
                the RMS delay spread, the coefficient $h_{u, s, c}(t)$ of (7.5-22) of TR 38.901 between
                transmit element $s$ and receive element $u$: the sum over the $M = 20$ rays of the
                cluster of the array responses of their angles, random initial phases and the Doppler
                shift of the velocity along the array axis (Sections 7.7.1 and 7.5); the first cluster
                of CDL-D and CDL-E holds a specular ray.",
            |q, _, _| Ok(Box::new(CdlBlock::new(&q)?)),
        ),
        builtin!(
            Waveform,
            "ofdm_tx",
            "Map every antenna's symbols on resource grids with pilots and OFDM-modulate them (power K/(LN) per sample).",
            OfdmTxSpec,
            needs[Samples],
            gives[Ofdm],
            |q, _, _| Ok(Box::new(OfdmTx::new(&q)?)),
        ),
        builtin!(
            Waveform, "ofdm_rx",
            "Demodulate the OFDM grids, estimate the channel and detect every data resource element; output the symbols and their noise variances.",
            OfdmRxSpec,
            needs [Samples, Constellation, Ofdm],
            gives [Noise, Llr],
            |q, _, _| Ok(Box::new(OfdmRx::new(&q)?)),
        ),
        builtin!(
            Waveform, "mimo_rx",
            "Detect a single-carrier link over flat fading with the known channel; output the symbols and their noise variances.",
            DetectorSpec,
            needs [Samples, Constellation, Csi],
            gives [Noise, Llr],
            |q, _, _| Ok(Box::new(MimoRx(Detection::new(&q)?))),
        ),
    ]
}

#[cfg(test)]
mod tests;

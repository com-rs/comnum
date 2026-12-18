//! Multi-stream containers: bits, log-likelihood ratios, symbols, labels and waveforms.
//!
//! Every container is two-dimensional, streams × elements, in standard (row-major)
//! layout; SISO is `n_streams == 1`. MIMO, polarisation multiplexing and space-division
//! multiplexing therefore reuse the same blocks. [`DualPol`], the two polarisations of
//! an optical field as two vectors, is kept for the slice-based optical blocks.
//!
//! # Model
//!
//! The sign convention of the log-likelihood ratios is fixed library-wide: a positive
//! LLR favours the bit 0,
//!
//! $$
//! L(b) = \ln \frac{P(b = 0 \mid y)}{P(b = 1 \mid y)}
//! $$
//!
//! # Examples
//! ```
//! use comnum_core::signal::{Bits, Signal};
//! use comnum_core::units::Hertz;
//! let b = Bits::from_stream(vec![0, 1, 1, 0]).unwrap();
//! assert_eq!((b.n_streams(), b.len()), (1, 4));
//! let s = Signal::zeros(2, 1024, Hertz(64e9));
//! assert_eq!((s.n_streams(), s.len()), (2, 1024));
//! assert_eq!(s.stream(1).len(), 1024);
//! ```

use crate::C64;
use crate::error::{Error, Result, same_len};
use crate::units::Hertz;
use ndarray::{Array2, ArrayView1, ArrayViewMut1};

/// The magnitude of the LLR of a bit taken as known: $+30$ for a known 0 (a filler or
/// shortened bit of a rate matching), $\pm 30$ for a decision whose counter-hypothesis
/// left a tree search; $e^{-30} \approx 10^{-13}$, a probability no channel output
/// reaches, and small enough for the check-node products of the decoders.
pub const KNOWN_BIT_LLR: f64 = 30.0;

/// The hard decisions of log-likelihood ratios: a negative LLR is a 1, any other a 0
/// (see the module for the sign convention).
///
/// # Examples
/// ```
/// use comnum_core::signal::hard_decisions;
/// assert_eq!(hard_decisions(&[2.0, -0.5, 0.0]), vec![0, 1, 0]);
/// ```
pub fn hard_decisions(llr: &[f64]) -> Vec<u8> {
    llr.iter().map(|l| u8::from(*l < 0.0)).collect()
}

macro_rules! container {
    ($(#[$doc:meta])* $name:ident, $elem:ty, $zero:expr) => {
        $(#[$doc])*
        #[derive(Clone, Debug, PartialEq, Default)]
        pub struct $name(Array2<$elem>);

        impl $name {
            /// A container from a `[n_streams, n]` array.
            pub fn new(data: Array2<$elem>) -> $name {
                $name(data.as_standard_layout().into_owned())
            }

            /// `n_streams` streams of `n` zeros.
            pub fn zeros(n_streams: usize, n: usize) -> $name {
                $name(Array2::from_elem((n_streams, n), $zero))
            }

            /// One stream.
            ///
            /// # Errors
            /// Never in practice; the signature matches [`Self::from_streams`].
            pub fn from_stream(v: Vec<$elem>) -> Result<$name> {
                let n = v.len();
                Array2::from_shape_vec((1, n), v)
                    .map($name)
                    .map_err(|e| Error::Shape(e.to_string()))
            }

            /// Several streams of equal length.
            ///
            /// # Errors
            /// [`Error::Shape`] if the streams have different lengths.
            pub fn from_streams(streams: &[Vec<$elem>]) -> Result<$name> {
                let n = streams.first().map_or(0, Vec::len);
                for s in streams {
                    same_len(s.len(), n, "streams")?;
                }
                let flat: Vec<$elem> = streams.iter().flatten().copied().collect();
                Array2::from_shape_vec((streams.len(), n), flat)
                    .map($name)
                    .map_err(|e| Error::Shape(e.to_string()))
            }

            /// Number of streams.
            pub fn n_streams(&self) -> usize {
                self.0.nrows()
            }

            /// Number of elements per stream.
            pub fn len(&self) -> usize {
                self.0.ncols()
            }

            /// Whether the streams are empty.
            pub fn is_empty(&self) -> bool {
                self.0.is_empty()
            }

            /// Stream `i` as a slice (the layout is always standard).
            pub fn stream(&self, i: usize) -> &[$elem] {
                let n = self.len();
                &self.as_slice()[i * n..(i + 1) * n]
            }

            /// Stream `i` as an `ndarray` view.
            pub fn stream_view(&self, i: usize) -> ArrayView1<'_, $elem> {
                self.0.row(i)
            }

            /// Stream `i` as a mutable `ndarray` view.
            pub fn stream_view_mut(&mut self, i: usize) -> ArrayViewMut1<'_, $elem> {
                self.0.row_mut(i)
            }

            /// All the elements, stream after stream.
            pub fn as_slice(&self) -> &[$elem] {
                self.0.as_slice().unwrap_or(&[])
            }

            /// Make `self` the single stream `x`, reusing its storage when the length is
            /// unchanged (ADR 0011).
            pub fn set_stream(&mut self, x: &[$elem]) {
                self.resize(1, x.len());
                self.as_slice_mut().copy_from_slice(x);
            }

            /// Make `self` a copy of `a`, reusing its storage when the shape is
            /// unchanged (ADR 0011).
            pub fn assign(&mut self, a: &Array2<$elem>) {
                self.resize(a.nrows(), a.ncols());
                self.0.assign(a);
            }

            /// Stream `i` as a mutable slice.
            pub fn stream_mut(&mut self, i: usize) -> &mut [$elem] {
                let n = self.len();
                &mut self.as_slice_mut()[i * n..(i + 1) * n]
            }

            /// All the elements, stream after stream, mutable.
            pub fn as_slice_mut(&mut self) -> &mut [$elem] {
                self.0.as_slice_mut().unwrap_or(&mut [])
            }

            /// The underlying `[n_streams, n]` array.
            pub fn as_array(&self) -> &Array2<$elem> {
                &self.0
            }

            /// The underlying array, mutable.
            pub fn as_array_mut(&mut self) -> &mut Array2<$elem> {
                &mut self.0
            }

            /// Resize to `n_streams × n` (the content is reset when the shape changes),
            /// so that an `_into` method can reuse a caller-owned buffer.
            pub fn resize(&mut self, n_streams: usize, n: usize) {
                if self.0.dim() != (n_streams, n) {
                    self.0 = Array2::from_elem((n_streams, n), $zero);
                }
            }
        }
    };
}

container!(
    /// Hard bits, one row per stream; the values are 0 or 1.
    Bits,
    u8,
    0
);
container!(
    /// Log-likelihood ratios, one row per stream (positive favours 0, see the module
    /// documentation).
    Llr,
    f64,
    0.0
);
container!(
    /// Complex symbols at one sample per symbol, one row per stream.
    Symbols,
    C64,
    C64::new(0.0, 0.0)
);
container!(
    /// The labels of symbols, one row per stream: the index $a \in \\{0, \dots, M - 1\\}$
    /// of every symbol of an alphabet of $M$ (a chirp of chirp spread spectrum, a level of
    /// continuous-phase modulation, a point of a constellation), the input and the
    /// decisions of the waveforms that carry an index (`Modulate<Labels>`).
    Labels,
    usize,
    0
);

/// A complex baseband waveform, `[n_streams, n_samples]`, with its sample rate: the
/// container of `dspnum_core::signal`, re-exported at its former path.
pub use dspnum_core::signal::Signal;

/// A field in two polarisations, `x` and `y`, of equal length.
#[derive(Clone, Debug, PartialEq)]
pub struct DualPol {
    /// Polarisation x.
    pub x: Vec<C64>,
    /// Polarisation y.
    pub y: Vec<C64>,
}

impl DualPol {
    /// Two polarisations of equal length.
    ///
    /// # Errors
    /// [`Error::Shape`] if the lengths differ.
    pub fn new(x: Vec<C64>, y: Vec<C64>) -> Result<DualPol> {
        same_len(x.len(), y.len(), "polarisations")?;
        Ok(DualPol { x, y })
    }

    /// Number of samples per polarisation.
    pub fn len(&self) -> usize {
        self.x.len()
    }

    /// Whether the field is empty.
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Mean total power `mean(|x|² + |y|²)`.
    pub fn power(&self) -> f64 {
        let n = self.len().max(1) as f64;
        self.x.iter().chain(&self.y).map(C64::norm_sqr).sum::<f64>() / n
    }

    /// Multiply both polarisations by `s`.
    pub fn scale(&mut self, s: f64) {
        for v in self.x.iter_mut().chain(self.y.iter_mut()) {
            *v *= s;
        }
    }

    /// The two polarisations as a two-stream [`Signal`].
    ///
    /// # Errors
    /// Never for a valid `DualPol`.
    pub fn to_signal(&self, sample_rate: Hertz) -> Result<Signal> {
        Signal::from_streams(&[self.x.clone(), self.y.clone()], sample_rate)
    }

    /// The field of a two-stream [`Signal`]: `x` its first stream, `y` its second (the
    /// inverse of [`DualPol::to_signal`]).
    ///
    /// # Errors
    /// [`Error::Shape`] unless the signal has exactly two streams.
    pub fn from_signal(s: &Signal) -> Result<DualPol> {
        same_len(s.n_streams(), 2, "streams of a dual-polarisation field")?;
        Ok(DualPol { x: s.stream(0).to_vec(), y: s.stream(1).to_vec() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setters_reuse_the_storage_of_an_unchanged_shape() {
        let mut b = Bits::zeros(2, 3);
        let p = b.as_slice().as_ptr();
        b.assign(&Array2::from_elem((2, 3), 1));
        b.stream_mut(1)[0] = 0;
        assert_eq!((b.as_slice().as_ptr(), b.as_slice()), (p, &[1, 1, 1, 0, 1, 1][..]));
    }

    #[test]
    fn streams_and_reshape() {
        let s = Signal::from_streams(&[vec![C64::new(1.0, 0.0); 3], vec![C64::new(0.0, 2.0); 3]], Hertz(1.0)).unwrap();
        assert!(Symbols::from_streams(&[vec![C64::new(0.0, 0.0); 2], vec![]]).is_err());
        let mut b = Bits::zeros(1, 2);
        b.resize(2, 5);
        assert_eq!((b.n_streams(), b.len(), b.as_slice().len()), (2, 5, 10));
        let d = DualPol::from_signal(&s).unwrap();
        assert_eq!(d.to_signal(Hertz(1.0)).unwrap(), s);
        assert!((d.power() - 5.0).abs() < 1e-12);
    }
}

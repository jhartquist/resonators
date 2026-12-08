use std::fs::File;

use npyz::NpyFile;
use resonators::{Resonator, ResonatorBank, ResonatorConfig};
use zip::ZipArchive;

const SAMPLE_RATE: f32 = 44100.0;
const HOP_SIZE: usize = 256;
const TOLERANCE: f32 = 1e-3;

struct Fixture {
    signal: Vec<f32>,
    configs: Vec<ResonatorConfig>,
    // frame-major, indexed as [frame * n_bins + bin]
    ref_re: Vec<f32>,
    ref_im: Vec<f32>,
    n_frames: usize,
    n_bins: usize,
}

// An .npz is a zip of .npy files. Read with `zip` directly: npyz's own `npz`
// feature pins zip 0.6, which has open advisories.
fn read_array(npz: &mut ZipArchive<File>, name: &str) -> (Vec<u64>, Vec<f32>) {
    let npy = NpyFile::new(npz.by_name(&format!("{name}.npy")).unwrap()).unwrap();
    (npy.shape().to_vec(), npy.into_vec().unwrap())
}

impl Fixture {
    fn load() -> Self {
        let npz_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/chirp_88.npz");
        let mut npz = ZipArchive::new(File::open(npz_path).unwrap()).unwrap();

        let (_, signal) = read_array(&mut npz, "signal");
        let (_, freqs) = read_array(&mut npz, "freqs");
        let (_, alphas) = read_array(&mut npz, "alphas");
        let (shape, flat) = read_array(&mut npz, "ref"); // [frames, 2, bins]
        let n_frames = shape[0] as usize;
        let n_bins = shape[2] as usize;

        let mut ref_re = vec![0.0f32; n_frames * n_bins];
        let mut ref_im = vec![0.0f32; n_frames * n_bins];
        for f in 0..n_frames {
            for b in 0..n_bins {
                ref_re[f * n_bins + b] = flat[f * 2 * n_bins + b];
                ref_im[f * n_bins + b] = flat[f * 2 * n_bins + n_bins + b];
            }
        }

        let configs: Vec<ResonatorConfig> = freqs
            .iter()
            .zip(&alphas)
            .map(|(&f, &a)| ResonatorConfig::new(f, a, a))
            .collect();

        Self {
            signal,
            configs,
            ref_re,
            ref_im,
            n_frames,
            n_bins,
        }
    }
}

#[test]
fn bank_matches_reference() {
    let fx = Fixture::load();
    let mut bank = ResonatorBank::new(&fx.configs, SAMPLE_RATE);

    for frame in 0..fx.n_frames {
        let start = frame * HOP_SIZE;
        bank.process_samples(&fx.signal[start..start + HOP_SIZE]);

        for bin in 0..fx.n_bins {
            let c = bank.complex(bin);
            let idx = frame * fx.n_bins + bin;
            assert!(
                (c.re - fx.ref_re[idx]).abs() < TOLERANCE,
                "frame {frame} bin {bin} re: {} vs {}",
                c.re,
                fx.ref_re[idx]
            );
            assert!(
                (c.im - fx.ref_im[idx]).abs() < TOLERANCE,
                "frame {frame} bin {bin} im: {} vs {}",
                c.im,
                fx.ref_im[idx]
            );
        }
    }
}

#[test]
fn resonator_matches_reference() {
    let fx = Fixture::load();

    for bin in 0..fx.n_bins {
        let mut r = Resonator::new(fx.configs[bin], SAMPLE_RATE);
        for frame in 0..fx.n_frames {
            let start = frame * HOP_SIZE;
            r.process_samples(&fx.signal[start..start + HOP_SIZE]);
            let c = r.complex();
            let idx = frame * fx.n_bins + bin;
            assert!(
                (c.re - fx.ref_re[idx]).abs() < TOLERANCE,
                "frame {frame} bin {bin} re: {} vs {}",
                c.re,
                fx.ref_re[idx]
            );
            assert!(
                (c.im - fx.ref_im[idx]).abs() < TOLERANCE,
                "frame {frame} bin {bin} im: {} vs {}",
                c.im,
                fx.ref_im[idx]
            );
        }
    }
}

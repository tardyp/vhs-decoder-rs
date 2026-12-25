//! Opt-in quality upgrades that go beyond the `vhs-decode` pipeline. With every flag off the
//! decoder output is unchanged.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EnhanceOpts {
    pub secam_deck_bell: bool,
    pub secam_narrow: bool,
    pub fm_declick: bool,
    pub fm_track: bool,
    pub nlde: bool,
    pub hsync_local: bool,
    pub tbc_smooth: bool,
    pub dod_local: bool,
}

impl EnhanceOpts {
    const ALL: Self = Self {
        secam_deck_bell: true,
        secam_narrow: true,
        fm_declick: true,
        fm_track: true,
        nlde: true,
        hsync_local: true,
        tbc_smooth: true,
        dod_local: true,
    };

    /// Turn on the upgrade selected by a command-line flag. Returns false for an unknown flag.
    pub fn set(&mut self, flag: &str) -> bool {
        match flag {
            // Non-linear de-emphasis trades sharpness for grain, so it stays a separate choice.
            "--enhance" => *self = Self { nlde: self.nlde, ..Self::ALL },
            "--secam_deck_bell" => self.secam_deck_bell = true,
            "--secam_narrow" => self.secam_narrow = true,
            "--fm_declick" => self.fm_declick = true,
            "--fm_track" => self.fm_track = true,
            "--nlde" => self.nlde = true,
            "--hsync_local" => self.hsync_local = true,
            "--tbc_smooth" => self.tbc_smooth = true,
            "--dod_local" => self.dod_local = true,
            _ => return false,
        }
        true
    }
}

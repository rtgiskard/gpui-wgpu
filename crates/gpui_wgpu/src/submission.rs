//! Shared queue progress. Both resource owners see the same completion snapshot
//! throughout preparation. Only queue callbacks touch the atomic watermark.
use std::{
    cell::Cell,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

pub(crate) const MAX_PENDING_SUBMISSIONS: u64 = 8;

#[derive(Default)]
pub(crate) struct SubmissionTracker {
    completed: Arc<AtomicU64>,
    observed: Cell<u64>,
    submitted: Cell<u64>,
    preparing: Cell<bool>,
    retry: Cell<Option<u64>>,
    #[cfg(test)]
    hold: Cell<Option<u64>>,
}

impl SubmissionTracker {
    pub(crate) fn begin_frame(&self, device: &wgpu::Device) {
        self.poll(device);
        // The new scene supersedes all requests from the previous one.
        self.retry.set(None);
    }

    pub(crate) fn poll(&self, device: &wgpu::Device) -> u64 {
        debug_assert!(!self.preparing.get());
        if self.completed.load(Ordering::Acquire) < self.submitted() {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        let completed = self.completed.load(Ordering::Acquire);
        #[cfg(test)]
        let completed = completed.min(self.hold.get().unwrap_or(u64::MAX));
        self.observed.set(completed);
        completed
    }

    pub(crate) fn observed(&self) -> u64 {
        self.observed.get()
    }
    pub(crate) fn submitted(&self) -> u64 {
        self.submitted.get()
    }
    pub(crate) fn pending(&self) -> bool {
        self.observed() < self.submitted()
    }

    pub(crate) fn retry_after(&self, serial: u64) {
        debug_assert!(serial > self.observed() && serial <= self.submitted());
        self.retry
            .set(Some(self.retry.get().map_or(serial, |old| old.min(serial))));
    }

    pub(crate) fn defer_retry_until_submission(&self) {
        debug_assert!(self.preparing.get());
        if self.retry.get().is_some() {
            self.retry.set(Some(self.submitted() + 1));
        }
    }

    pub(crate) fn take_redraw(&self, discard: bool) -> bool {
        if discard {
            self.retry.set(None);
            return false;
        }
        if self
            .retry
            .get()
            .is_some_and(|serial| serial <= self.observed())
        {
            self.retry.set(None);
            return true;
        }
        false
    }

    /// Check capacity before allocating. Only mark work once a resource needs retirement.
    pub(crate) fn next(&self) -> Option<u64> {
        if self.submitted() - self.observed() >= MAX_PENDING_SUBMISSIONS {
            self.retry_after(self.observed() + 1);
            return None;
        }
        Some(self.submitted() + 1)
    }

    pub(crate) fn mark_used(&self) {
        self.preparing.set(true);
    }

    /// Also called after flushing staged uploads on a failed recording.
    pub(crate) fn submit(&self, queue: &wgpu::Queue) {
        if !self.preparing.replace(false) {
            return;
        }
        let serial = self.submitted() + 1;
        self.submitted.set(serial);
        let completed = self.completed.clone();
        queue.on_submitted_work_done(move || {
            completed.fetch_max(serial, Ordering::Release);
        });
    }
}

#[cfg(test)]
impl SubmissionTracker {
    pub(crate) fn hold_completion(&self, until: Option<u64>) {
        self.hold.set(until);
    }
    pub(crate) fn completion_handle(&self) -> std::sync::Weak<AtomicU64> {
        Arc::downgrade(&self.completed)
    }
    pub(crate) fn preparing(&self) -> bool {
        self.preparing.get()
    }
    pub(crate) fn saturate(&self) {
        self.preparing.set(false);
        self.submitted
            .set(self.observed() + MAX_PENDING_SUBMISSIONS);
    }
    pub(crate) fn complete_all(&self) {
        self.completed.store(self.submitted(), Ordering::Release);
    }
}

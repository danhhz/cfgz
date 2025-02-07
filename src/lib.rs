//! Dynamically-updatable configuration focused on ergonomics.
//!
//! The primary goal of this library is to make dynamic configuration easy
//! enough that one never feels the need to hardcode a magic constant.
//! Similarly, it should be just as easy to wrap code in "feature flags", both
//! for initial rollout and for emergencies.
//!
//! Once the plumbing has been established, the theoretical minimum for adding a
//! new flag is 1) define it and 2) use it. This library achieves that minimum:
//!
//! ```rust
//! # use cfgz::*;
//! const FOO: Config<bool> = new!("foo", false, "description");
//! fn bar(cfgs: &Configs) {
//!     eprintln!("{}", FOO.get(cfgs));
//! }
//! ```
//!
//! To establish the plumbing:
//!
//! - [Configs] is a bag of config values. A cloned copy will share values with
//!   the original (i.e. an update to either will affect both). Cloning is
//!   marginally expensive, but all methods (other than registering new configs)
//!   take `&self` so it's possible to pass it around in an `Arc`.
//! - However, [Configs::default] or [Configs::registered] will get you a new
//!   bag of configs _disconnected_ from previous ones. This allows for unit
//!   tests, etc to avoid interfering with each other.
//! - For convenience, every defined config is added to a static, global
//!   registry. However, note that this is just the set of available configs.
//!   Each call to [Configs::registered] returns a new, independant bag of
//!   configs.
//! - [Config::get] involves looking up the config by name in a `BTreeMap`. To
//!   amortize this, use [Config::shared] and [ConfigShared::get]. This latter
//!   is just an atomic load or mutex lock.

use std::any;
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::{Arc, Mutex};

/// Metadata about a dynamically updateable configuration value.
#[derive(Clone, Debug)]
pub struct Config<T: ConfigType> {
    pub name: &'static str,
    pub default: T::Const,
    pub desc: &'static str,
    pub file: Option<&'static str>,
    pub line: Option<u32>,
}

impl<T: ConfigType> Config<T> {
    /// Helper for [Configs::get].
    pub fn get(&self, cfgs: &Configs) -> T {
        cfgs.get(self)
    }

    /// Amortizes the cost of looking this config up in the set by name.
    ///
    /// Returns a value that can cheaply (atomic load/mutex lock) return the
    /// value of this config in the passed set.
    pub fn shared(&self, cfgs: &Configs) -> ConfigShared<T> {
        ConfigShared(cfgs.shared(self).clone())
    }

    /// Helper for [Configs::set].
    pub fn set(&self, cfgs: &Configs, val: impl Into<T>) {
        cfgs.set(self, val)
    }
}

/// Constructs a [Config] and adds it to the static, global registry (see
/// [Configs::registered]).
#[macro_export]
macro_rules! new {
    ($name:expr, $default:expr, $desc:expr) => {{
        #[cfg(feature = "registry")]
        {
            inventory::submit! {
                $crate::registry::Entry(||{
                    ($name, ConfigVal::from($default))
                })
            };
        }

        Config {
            name: $name,
            default: $default,
            desc: $desc,
            file: Some(std::file!()),
            line: Some(std::line!()),
        }
    }};
}

/// A type that can be used as a configuation value.
pub trait ConfigType: Into<ConfigVal> {
    type Const: Into<ConfigVal> + Clone;
    type Shared: Send + Sync + 'static;

    fn get(val: &Self::Shared) -> Self;
    fn downcast(val: &ConfigVal) -> Option<&Arc<Self::Shared>>;
}

/// See [Config::shared].
#[derive(Clone, Debug)]
pub struct ConfigShared<T: ConfigType>(Arc<T::Shared>);

impl<T: ConfigType> ConfigShared<T> {
    /// See [Configs::get].
    pub fn get(&self) -> T {
        T::get(&self.0)
    }
}

/// A set of named dynamically updateable configuration values.
#[derive(Default, Clone)]
pub struct Configs {
    by_name: BTreeMap<String, ConfigVal>,
}

impl Configs {
    /// Returns every [Config] constructed in this binary (via linker magic).
    #[cfg(feature = "registry")]
    pub fn registered() -> Self {
        let by_name = inventory::iter::<registry::Entry>()
            .map(|x| (x.0)())
            .map(|(name, val)| (name.to_owned(), val))
            .collect();
        Configs { by_name }
    }

    /// Helper for [Self::reg] to allow chaining.
    pub fn add<T: ConfigType>(mut self, meta: &Config<T>) -> Self {
        self.reg(meta);
        self
    }

    /// Adds the given [Config] definition to this set.
    pub fn reg<T: ConfigType>(&mut self, meta: &Config<T>) -> &mut Self {
        let val = meta.default.clone().into();
        let prev = self.by_name.insert(meta.name.to_owned(), val);
        assert!(prev.is_none());
        self
    }

    /// Returns the current value of the given config.
    pub fn get<T: ConfigType>(&self, meta: &Config<T>) -> T {
        T::get(self.shared(meta))
    }

    /// Updates the current value of the given config, in this set as well as
    /// any others linked via `clone`.
    pub fn set<T: ConfigType>(&self, meta: &Config<T>, val: impl Into<T>) {
        self.val(meta).set(T::into(val.into()))
    }

    /// Updates the current value of the given config, in this set as well as
    /// any others linked via `clone`.
    pub fn apply(&self, update: ConfigUpdate) {
        let Some(val) = self.by_name.get(&update.name) else {
            panic!("config {} not registered to set", update.name)
        };
        val.set(update.val)
    }

    /// Returns the name and current value of every config registered to this
    /// set.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &ConfigVal)> {
        self.by_name.iter()
    }

    fn val<T: ConfigType>(&self, meta: &Config<T>) -> &ConfigVal {
        let Some(val) = self.by_name.get(meta.name) else {
            panic!("config {} not registered to set", meta.name)
        };
        val
    }

    fn shared<T: ConfigType>(&self, meta: &Config<T>) -> &Arc<T::Shared> {
        let Some(val) = T::downcast(self.val(meta)) else {
            panic!(
                "config {} was not of the expected type {}",
                meta.name,
                any::type_name::<T>(),
            )
        };
        val
    }
}

/// An abstract representation of setting a config to a new value.
///
/// Intended to be serialized for RPC and/or made durable.
#[derive(Clone)]
pub struct ConfigUpdate {
    pub name: String,
    pub val: ConfigVal,
}

impl ConfigUpdate {
    /// Constructs a new [ConfigUpdate] representing setting the given config to
    /// the given value.
    ///
    /// No changes are made to any config values by this method. See
    /// [Configs::apply].
    pub fn new<T: ConfigType>(meta: &Config<T>, val: impl Into<T>) -> Self {
        ConfigUpdate {
            name: meta.name.to_owned(),
            val: T::into(val.into()),
        }
    }
}

/// An object-safe represenation of a shared config value.
#[derive(Clone)]
pub enum ConfigVal {
    Bool(Arc<AtomicBool>),
    // TODO: Use AtomicArc (or something like it) instead of the Mutex.
    String(Arc<Mutex<Arc<String>>>),
}

impl ConfigVal {
    fn set(&self, val: ConfigVal) {
        match (self, &val) {
            (ConfigVal::Bool(s), ConfigVal::Bool(v)) => s.store(bool::get(v), SeqCst),
            (ConfigVal::String(s), ConfigVal::String(v)) => {
                *s.lock().unwrap() = <Arc<String>>::get(v)
            }
            (ConfigVal::Bool(_), _) | (ConfigVal::String(_), _) => {
                panic!("cannot set {:?} type to {:?}", self, val)
            }
        }
    }
}

#[cfg(feature = "registry")]
#[doc(hidden)]
pub mod registry {
    pub struct Entry(pub fn() -> (&'static str, crate::ConfigVal));
    inventory::collect!(Entry);
}

mod impls {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering::SeqCst;
    use std::sync::Arc;

    use super::*;

    impl ConfigType for bool {
        type Const = bool;
        type Shared = AtomicBool;
        fn get(val: &AtomicBool) -> bool {
            val.load(SeqCst)
        }
        fn downcast(val: &ConfigVal) -> Option<&Arc<Self::Shared>> {
            let ConfigVal::Bool(x) = val else {
                return None;
            };
            Some(x)
        }
    }

    impl ConfigType for Arc<String> {
        type Const = &'static str;
        type Shared = Mutex<Arc<String>>;
        fn get(val: &Mutex<Arc<String>>) -> Arc<String> {
            val.lock().unwrap().clone()
        }
        fn downcast(val: &ConfigVal) -> Option<&Arc<Self::Shared>> {
            let ConfigVal::String(x) = val else {
                return None;
            };
            Some(x)
        }
    }

    impl From<bool> for ConfigVal {
        fn from(value: bool) -> Self {
            ConfigVal::Bool(Arc::new(value.into()))
        }
    }

    impl From<&'static str> for ConfigVal {
        fn from(value: &'static str) -> Self {
            ConfigVal::from(Arc::new(value.to_owned()))
        }
    }

    impl From<Arc<String>> for ConfigVal {
        fn from(value: Arc<String>) -> Self {
            ConfigVal::String(Arc::new(value.into()))
        }
    }

    impl std::fmt::Display for ConfigVal {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                ConfigVal::Bool(x) => bool::get(x).fmt(f),
                ConfigVal::String(x) => <Arc<String>>::get(x).fmt(f),
            }
        }
    }

    impl std::fmt::Debug for ConfigVal {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            std::fmt::Display::fmt(self, f)
        }
    }

    /// Use the prometheus scrape format as the display format
    impl std::fmt::Display for Configs {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            // TODO: Proper escaping.
            for (name, val) in &self.by_name {
                let () = f.write_fmt(format_args!("{} {}\n", name, val))?;
            }
            Ok(())
        }
    }

    /// For brevity, pretend this is a struct with the contained values as names.
    impl std::fmt::Debug for Configs {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let mut x = f.debug_struct("ConfigSet");
            for (name, val) in &self.by_name {
                x.field(name, val);
            }
            x.finish()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOOL: Config<bool> = new!("bool", false, "a");
    const STRING: Config<Arc<String>> = new!("string", "foo", "b");

    #[test]
    fn cfgz() {
        let cfgs = Configs::default().add(&BOOL).add(&STRING);
        let b = BOOL.shared(&cfgs);
        let s = STRING.shared(&cfgs);

        // Verify defaults
        assert_eq!(BOOL.get(&cfgs), false);
        assert_eq!(b.get(), false);
        assert_eq!(*STRING.get(&cfgs), "foo");
        assert_eq!(*s.get(), "foo");

        // Update via direct set
        BOOL.set(&cfgs, true);
        STRING.set(&cfgs, "bar".to_owned());
        assert_eq!(BOOL.get(&cfgs), true);
        assert_eq!(b.get(), true);
        assert_eq!(*STRING.get(&cfgs), "bar");
        assert_eq!(*s.get(), "bar");

        // Update via ConfigUpdate
        let updates = vec![
            ConfigUpdate::new(&BOOL, false),
            ConfigUpdate::new(&STRING, "baz".to_owned()),
        ];
        updates.into_iter().for_each(|x| cfgs.apply(x));
        assert_eq!(BOOL.get(&cfgs), false);
        assert_eq!(b.get(), false);
        assert_eq!(*STRING.get(&cfgs), "baz");
        assert_eq!(*s.get(), "baz");
    }

    #[test]
    fn fmt() {
        let cfgs = Configs::default().add(&BOOL).add(&STRING);
        assert_eq!(format!("{}", cfgs), "bool false\nstring foo\n");
        assert_eq!(
            format!("{:?}", cfgs),
            "ConfigSet { bool: false, string: foo }"
        );
    }

    #[test]
    #[cfg(feature = "registry")]
    fn reg() {
        let cfgs = Configs::registered();
        assert_eq!(BOOL.get(&cfgs), false);
        assert_eq!(*STRING.get(&cfgs), "foo");
    }
}

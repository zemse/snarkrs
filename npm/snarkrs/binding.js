'use strict'

// The Node addon for this platform, from the @snarkrs/<platform> package npm installed
// through optionalDependencies, or from npm/platforms in a checkout (`make npm-native`).

const path = require('node:path')

function libc() {
  if (process.platform !== 'linux') return ''
  const report = process.report && process.report.getReport()
  return report && report.header && report.header.glibcVersionRuntime ? 'gnu' : 'musl'
}

const PLATFORMS = {
  'darwin-arm64': 'darwin-arm64',
  'linux-x64-gnu': 'linux-x64-gnu',
  'linux-arm64-gnu': 'linux-arm64-gnu',
  'win32-x64': 'win32-x64-msvc',
}

function load() {
  const key = [process.platform, process.arch, libc()].filter(Boolean).join('-')
  const name = PLATFORMS[key]
  if (!name) {
    throw new Error(
      `snarkrs has no prebuilt addon for ${key}. Supported: ${Object.keys(PLATFORMS).join(', ')}. ` +
        'The Rust crate builds anywhere: cargo install snarkrs.',
    )
  }
  const local = path.join(__dirname, '..', 'platforms', name, `snarkrs.${name}.node`)
  try {
    return require(local)
  } catch (e) {
    if (e.code !== 'MODULE_NOT_FOUND') throw e
  }
  try {
    return require(`@snarkrs/${name}`)
  } catch (e) {
    if (e.code !== 'MODULE_NOT_FOUND') throw e
    throw new Error(
      `snarkrs: @snarkrs/${name} is not installed. It is an optional dependency of @snarkrs/native; ` +
        'reinstall without --no-optional (or --omit=optional) so npm can add it.',
    )
  }
}

module.exports = load()

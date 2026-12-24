#!/usr/bin/env node
'use strict'

// The snarkrs command line, run in this process by the addon: `npx snarkrs groth16 prove ...`
// takes the same line, prints the same output and exits with the same code as `snarkjs`.
process.exitCode = require('../binding.js').runCli(process.argv.slice(2))

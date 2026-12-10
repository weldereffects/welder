# Welder OFX plugin exception

Additional permission under section 7 of the GNU Affero General Public License, version 3
("AGPL-3.0"), granted by the copyright holders of Welder.

## Permission

If you write, compile, distribute or sell an **OFX plugin** that Welder loads through the OpenFX
plugin interface, the AGPL-3.0 does not apply to that plugin because of that use. You may license
your plugin under any terms you choose, including closed-source and commercial terms, and Welder
may load and run it, and you may ship it alongside Welder.

## Definitions

- An **OFX plugin** is a separately compiled binary (an `.ofx` file, usually inside an
  `.ofx.bundle` folder) that Welder finds and loads at run time and that talks to Welder only
  through the OpenFX API: the functions, suites, properties and actions defined by the OpenFX
  standard headers (`third_party/openfx`, BSD-3-Clause), and any OpenFX extension suites that
  Welder publishes for plugins.
- The plugin may be built with the OpenFX headers and the OpenFX support libraries, which keep
  their own BSD licence.

## What this does not cover

- Welder itself, and any modified version of Welder, stays under the AGPL-3.0. Changes to the
  OFX host (`src/ofx/`) or to any other part of Welder are covered by the AGPL-3.0 as usual.
- A plugin that copies Welder's source code into itself, or links Welder's own code into itself,
  is not an OFX plugin under this exception for that copied code.

## For people who change Welder

If you modify Welder, you may extend this exception to your version, but you are not required
to. If you do not want to, delete this file from your version.

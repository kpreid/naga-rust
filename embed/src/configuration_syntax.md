# Configuration

The available configuration options are:

* `allow_unimplemented = true | false` (default: `false`):

  Whether to allow the translated code to panic on entering code that cannot be
  translated, rather than failing the entire translation.

* `debug_printf_destination_macro = my_macro_name_here` (default: `::std::eprintln`):
    
  The destination of debug printf statements in the shader code.
  
  Must be the name (without `!`) of a macro which accepts a format string and arguments,
  such as `eprintln` or `panic`.
  Currently, only single identifiers, not paths, are supported.
  
  The default is `::std::eprintln`.
  This default may be changed in the future to ignore debug printfs by default,
  or to error if they are found.

* `explicit_types = true | false` (default: `true`):

  Whether the translated code contains explicit types when they could be omitted.

* `include_documentation = true | false` (default: `false`):

  Whether the translated code includes documentation.

  If the shader documentation has code blocks or indented text, translating documentation
  may result in creating spurious failing Rust doc-tests; therefore, it is optional.

* `include_functions = true | false` (default: `true`):

  Whether the translated code includes functions.

  This may be disabled to produce an output containing only `struct`s and `const`s,
  and remove any requirement to specify a `global_struct` or `resource_struct`.   

* `public_items = true | false` (default: `false`):

  Whether generated items have `pub` visibility instead of private.
  
  This option applies to all functions, methods, constants, and structs, and
  all fields of generated structs.
  It affects both structs translated from the shader code, and the
  `global_struct` and `resource_struct` if present.

* `global_struct = StructNameHere`:

  Allow declarations of private global variables, generate a struct with the given name to hold
  them, and make all functions methods of that struct.

  The struct has one constructor method, which is declared as either
  `const fn new()` or `const fn new(resources: &ResourceStructName)`
  depending on whether `resource_struct` is also set.
  If there are no parameters, then it also implements [`Default`].

* `resource_struct = StructNameHere`:

  Allow declarations of resources (uniforms), generate a struct with the given name to hold
  them, and make all functions methods of that struct if `global_struct` is not also set.

* `rule(condition => effect)` or<br>
  `rule(effect)`:

  Defines rules that modify how specific parts of the shader are translated to Rust.

  The available **conditions** are:

  * `function(function_name_here)`: matches a single function according to its name in the shader code.
  * `struct(StructNameHere)`: matches a single struct according to its name in the shader code.

  The available **effects** are:

  * `derive(DeriveMacroNameHere)`: Adds `#[derive(DeriveMacroNameHere)]` to the translated struct.
  * `inline()` | `inline(always)` | `inline(never)`: Adds `#[inline]` to the translated function.

<!-- SIMD is not yet implemented! This flag will do nothing or break things!

* `simd = true | false` (default: `false`):

  Whether to generate code that processes multiple input values simultaneously.

  If this is `true`, input must be provided in groups of 4.
  If this is `false`, shader code cannot use derivative and subgroup operations.

-->
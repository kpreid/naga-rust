use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString as _};
use alloc::vec;
use alloc::vec::Vec;

use arrayvec::ArrayVec;
use naga::{
    Expression, Handle, Module, TypeInner, back,
    proc::{self, NameKey},
    valid::ModuleInfo,
};

use crate::Effect;
use crate::config::{RuleInput, WriterFlags};
use crate::conv::{self, BinOpClassified};
use crate::logic::{GlobalLocation, GlobalTranslation, Indirection, TypeTranslation};
use crate::ra;
use crate::{Config, Error};

// -------------------------------------------------------------------------------------------------

/// Reserved prefix for the functions that use types chosen for the convenience of
/// execution of the shader rather than for convenient public API.
const FN_INTERNAL_TYPES_PREFIX: &str = "v_";

// -------------------------------------------------------------------------------------------------

/// [`naga`] backend allowing you to translate shader code in any language supported by Naga
/// to Rust code.
///
/// A `Translator` stores a [`Config`] and data structures that can be reused for translating
/// multiple Naga modules.
#[allow(missing_debug_implementations, reason = "TODO")]
pub struct Translator {
    config: Config,
    /// Ideally this map would contain [`Ident`], but [`proc::Namer`] doesn't work that way.
    names: naga::FastHashMap<NameKey, String>,
    namer: proc::Namer,
    named_expressions: naga::FastIndexMap<Handle<Expression>, ra::Ident>,
    resources_field_name: Option<ra::Ident>,
}

impl Translator {
    /// Creates a new [`Translator`].
    #[must_use]
    pub fn new(config: Config) -> Self {
        Translator {
            config,
            names: naga::FastHashMap::default(),
            namer: proc::Namer::default(),
            named_expressions: naga::FastIndexMap::default(),
            resources_field_name: None,
        }
    }

    fn reset(&mut self, module: &Module) {
        let Self {
            config,
            names,
            namer,
            named_expressions,
            resources_field_name,
        } = self;
        names.clear();
        namer.reset(
            module,
            conv::keywords_2024(),
            proc::KeywordSet::empty(),
            proc::CaseInsensitiveKeywordSet::empty(),
            &[FN_INTERNAL_TYPES_PREFIX],
            &mut self.names,
        );

        // Give the resources field a unique name, if we need one.
        *resources_field_name = (config.global_struct.is_some()
            && config.resource_struct.is_some())
        .then(|| ra::ident(namer.call("resources")));

        // TODO: We actually want to say “treat this as reserved but do not rename it”,
        // but Namer doesn’t have that option
        if let Some(g) = &config.global_struct {
            namer.call(&g.to_string());
        }
        if let Some(r) = &config.resource_struct {
            namer.call(&r.to_string());
        }
        named_expressions.clear();
    }

    /// Converts `module` to Rust code.
    ///
    /// This function’s behavior is independent of prior uses of this [`Translator`].
    ///
    /// `info` must be the result of validating `module` with [`naga::valid::Validator`].
    /// If `info` is incorrect or if some validation was bypassed with
    /// [`ValidationFlags`][naga::valid::ValidationFlags],
    /// then the result may not be valid Rust code or this function may panic.
    ///
    /// # Errors
    ///
    /// Returns an error if the module cannot be represented as Rust.
    pub fn translate_module(
        &mut self,
        module: &Module,
        info: &ModuleInfo,
    ) -> Result<crate::Rust, Error> {
        self.reset(module);

        let visibility = self.visibility();
        let mut top_level_items: Vec<ra::Item> = Vec::new();

        // Assert the runtime version.
        top_level_items.push(ra::Item::Const(ra::ConstItem {
            attributes: Vec::new(),
            visibility: ra::Visibility::Private,
            name: ra::Ident::UNDERSCORE,
            ty: ra::Type::Unit,
            value: ra::Expr::call_rt(
                ra::RtItem::AssertRtVersion,
                [ra::Expr::Array(
                    crate::RUNTIME_VERSION_COMPONENTS
                        .map(ra::Expr::LitU32)
                        .into(),
                )],
            ),
        }));

        // Translate all structs
        for (handle, ty) in module.types.iter() {
            if let TypeInner::Struct { ref members, .. } = ty.inner {
                top_level_items.extend(self.translate_struct_definition(
                    module,
                    handle,
                    ty.name.as_deref(),
                    members,
                )?);
            }
        }

        // Translate all named constants
        for (handle, _) in module.constants.iter().filter(|&(_, c)| c.name.is_some()) {
            top_level_items.push(ra::Item::Const(
                self.translate_global_constant(module, info, handle)?,
            ));
        }

        // Translate all pipeline-overridable constants (override declarations).
        // Note that we currently do not support overriding them in any way.
        for (handle, _) in module.overrides.iter().filter(|&(_, c)| c.name.is_some()) {
            top_level_items.push(ra::Item::Const(
                self.translate_override(module, info, handle)?,
            ));
        }

        // If we are using resources, write the `struct` that contains them.
        let any_resource_requires_lifetime = GlobalLocation::Resource
            .filter(module)
            .any(|(_, _, translation)| translation.requires_resource_struct_lifetime);
        let resource_lifetime_generics = if any_resource_requires_lifetime {
            ra::Generics::Lt(ra::Label::GLOBALS)
        } else {
            ra::Generics::None
        };
        {
            let mut resource_iter = GlobalLocation::Resource.filter(module);
            if let Some(ref resource_struct_name) = self.config.resource_struct {
                let resource_struct_ast = ra::StructItem {
                    attributes: vec![],
                    visibility,
                    name: resource_struct_name.clone(),
                    generics: resource_lifetime_generics,
                    fields: resource_iter
                        .map(|(handle, global, translation)| {
                            self.translate_global_variable_to_struct_field(
                                module,
                                global,
                                handle,
                                &translation,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                };

                top_level_items.push(ra::Item::Struct(resource_struct_ast));
            } else if let Some((_, example, _)) = resource_iter.next() {
                if self.config.flags.contains(WriterFlags::INCLUDE_FUNCTIONS) {
                    return Err(Error::ResourcesNotEnabled {
                        example: example.name.clone().unwrap_or_default(),
                    });
                } else {
                    // Not generating functions, so the resource struct is not mandatory.
                }
            }
        }

        let ref_to_resources_ty = self.config.resource_struct.as_ref().map(|name| {
            ra::Type::Ptr(
                ra::PtrKind::Shared(Some(ra::Label::GLOBALS)),
                Box::new(ra::Type::User(name.clone(), resource_lifetime_generics)),
            )
        });

        // If we are using global variables, write the `struct` that contains them.
        let global_lifetime_generics =
            if self.config.global_struct.is_some() && self.config.resource_struct.is_some() {
                ra::Generics::Lt(ra::Label::GLOBALS)
            } else {
                // We use the resource struct like it was the global struct if we have only the
                // former, so the `impl` must use those generics.
                resource_lifetime_generics
            };
        {
            let mut global_variable_iter = GlobalLocation::Variable.filter(module);
            if let Some(ref global_struct_name) = self.config.global_struct {
                let mut global_struct_fields = Vec::new();
                if let Some(ref ref_to_resources_ty) = ref_to_resources_ty {
                    global_struct_fields.push(ra::Field {
                        attributes: vec![],
                        visibility,
                        name: self.resource_struct_name(),
                        ty: ref_to_resources_ty.clone(),
                    });
                }
                for (handle, global, translation) in global_variable_iter {
                    global_struct_fields.push(self.translate_global_variable_to_struct_field(
                        module,
                        global,
                        handle,
                        &translation,
                    )?);
                }

                let global_struct_item = ra::StructItem {
                    attributes: vec![],
                    visibility,
                    name: global_struct_name.clone(),
                    generics: global_lifetime_generics,
                    fields: global_struct_fields,
                };
                top_level_items.push(ra::Item::Struct(global_struct_item));

                let global_struct_constructor_fn = ra::FunctionItem {
                    attributes: vec![],
                    visibility,
                    const_: true,
                    name: ra::Ident::NEW,
                    // Define new() function with parameter list depending on whether the resource
                    // struct is needed.
                    parameters: if let Some(ref_to_resources_ty) = ref_to_resources_ty {
                        vec![(
                            ra::Pattern::Binding(self.resource_struct_name()),
                            ref_to_resources_ty,
                        )]
                    } else {
                        vec![]
                    },
                    self_param: None,
                    return_type: ra::Type::Self_,
                    body: ra::Block::expr(ra::Expr::Struct(ra::Type::Self_, {
                        let mut fields = Vec::new();
                        if self.config.resource_struct.is_some() {
                            // Note that we reserve the name “resources” using the keyword set.
                            fields.push((
                                self.resource_struct_name(),
                                ra::Expr::Ident(self.resource_struct_name()),
                            ));
                        }
                        for (handle, global, _) in GlobalLocation::Variable.filter(module) {
                            fields.push((
                                self.name(&NameKey::GlobalVariable(handle)),
                                self.global_variable_as_field_initializer_expr(
                                    module, info, global,
                                )?,
                            ));
                        }
                        fields
                    })),
                };

                top_level_items.push(ra::Item::Impl(
                    global_lifetime_generics,
                    None,
                    ra::Type::User(global_struct_name.clone(), global_lifetime_generics),
                    vec![ra::Item::Function(global_struct_constructor_fn)],
                ));

                if self.config.resource_struct.is_none() {
                    // If the global struct doesn’t need a resource struct,
                    // then it can implement Default.
                    top_level_items.push(ra::Item::Impl(
                        global_lifetime_generics,
                        Some(ra::Trait::Default),
                        ra::Type::User(global_struct_name.clone(), global_lifetime_generics),
                        vec![ra::Item::Function(ra::FunctionItem {
                            attributes: Vec::new(),
                            visibility: ra::Visibility::Trait,
                            const_: false,
                            name: ra::Ident::DEFAULT,
                            self_param: None,
                            parameters: vec![],
                            return_type: ra::Type::Self_,
                            body: ra::Block::expr(ra::Expr::Call(
                                Box::new(ra::Expr::QualifiedPath(ra::Type::Self_, "new")),
                                vec![],
                            )),
                        })],
                    ));
                }
            } else if let Some((_, example, _)) = global_variable_iter.next() {
                if self.config.flags.contains(WriterFlags::INCLUDE_FUNCTIONS) {
                    return Err(Error::GlobalVariablesNotEnabled {
                        example: example.name.clone().unwrap_or_default(),
                    });
                } else {
                    // Not generating functions, so the global struct is not mandatory.
                }
            }
        }

        // Collects all items that go in the `impl Globals` if there is one.
        let mut maybe_impl_items: Vec<ra::Item> = Vec::new();

        if self.config.flags.contains(WriterFlags::INCLUDE_FUNCTIONS) {
            // Translate all regular functions (which may or may not go in an `impl` block).
            for (handle, function) in module.functions.iter() {
                let fun_info = &info[handle];

                let func_ctx = back::FunctionCtx {
                    ty: back::FunctionType::Function(handle),
                    info: fun_info,
                    expressions: &function.expressions,
                    named_expressions: &function.named_expressions,
                };

                // Translate the function
                maybe_impl_items.extend(self.translate_function(
                    module,
                    function,
                    &func_ctx,
                    |dc| dc.functions.get(&handle),
                    vec![],
                )?);
            }

            // Translate all entry points
            for (index, ep) in (0..=proc::EntryPointIndex::MAX).zip(module.entry_points.iter()) {
                // Note: We are not remembering that this is an entry point.
                // We might eventually want to carry over the workgroup_size in some form.
                let func_ctx = back::FunctionCtx {
                    ty: back::FunctionType::EntryPoint(index),
                    info: info.get_entry_point(usize::from(index)),
                    expressions: &ep.function.expressions,
                    named_expressions: &ep.function.named_expressions,
                };
                maybe_impl_items.extend(self.translate_function(
                    module,
                    &ep.function,
                    &func_ctx,
                    |dc| dc.entry_points.get(&usize::from(index)),
                    vec![],
                )?);
            }

            // If we are making methods rather than free functions, put them in an `impl` block
            if let Some(name) = self.config.impl_type() {
                top_level_items.push(ra::Item::Impl(
                    global_lifetime_generics,
                    None,
                    ra::Type::User(name.clone(), global_lifetime_generics),
                    maybe_impl_items,
                ))
            } else {
                top_level_items.extend(maybe_impl_items);
            }
        }

        Ok(crate::Rust {
            runtime_path: self.config.runtime_path.clone(),
            top_level_items,
        })
    }

    /// Translates a shader function to a pair of Rust functions.
    /// The shader function may be an entry point or not.
    /// Depending on the configuration it may be written as a method or a free function.
    fn translate_function(
        &mut self,
        module: &Module,
        func: &naga::Function,
        func_ctx: &back::FunctionCtx<'_>,
        doc_comment_getter: impl Fn(&naga::DocComments) -> Option<&Vec<String>> + Copy,
        extra_attributes: Vec<ra::Attribute>,
    ) -> Result<[ra::Item; 2], Error> {
        Ok([
            self.translate_function_inner(
                module,
                func,
                func_ctx,
                true,
                doc_comment_getter,
                extra_attributes,
            )?,
            self.translate_function_inner(
                module,
                func,
                func_ctx,
                false,
                doc_comment_getter,
                vec![],
            )?,
        ])
    }

    fn translate_function_inner(
        &mut self,
        module: &Module,
        func: &naga::Function,
        func_ctx: &back::FunctionCtx<'_>,
        is_public_shim: bool,
        doc_comment_getter: impl Fn(&naga::DocComments) -> Option<&Vec<String>> + Copy,
        mut attributes: Vec<ra::Attribute>,
    ) -> Result<ra::Item, Error> {
        let signature_type_translation = if is_public_shim {
            TypeTranslation::RustScalar
        } else {
            TypeTranslation::Simd
        };

        attributes.extend(self.translate_documentation(module, doc_comment_getter));

        let mut inlining = None;
        for effect in self.config.apply_rules(&RuleInput {
            function: func.name.as_deref(),
            r#struct: None,
        }) {
            if let Effect::Inline(i) = *effect {
                inlining = Some(i);
            }
        }
        if let Some(inline) = inlining {
            attributes.push(ra::Attribute::Inline(inline));
        }

        if !is_public_shim {
            // Don’t lint extra parentheses and such that we might emit.
            attributes.push(ra::Attribute::AllowFunctionBody {
                // ALLOW_UNIMPLEMENTED generates `panic!()`s which will often be
                // followed by code that is therefore unreachable.
                unreachable_code: self.config.flags.contains(WriterFlags::ALLOW_UNIMPLEMENTED),
            });
        }

        let shader_func_name = match func_ctx.ty {
            back::FunctionType::EntryPoint(index) => &self.names[&NameKey::EntryPoint(index)],
            back::FunctionType::Function(handle) => &self.names[&NameKey::Function(handle)],
        };
        let name_prefix = if is_public_shim {
            ""
        } else {
            FN_INTERNAL_TYPES_PREFIX
        };
        let rust_func_name = ra::ident(format!("{name_prefix}{shader_func_name}"));
        let visibility = if is_public_shim {
            self.visibility()
        } else {
            ra::Visibility::Private
        };

        let self_param = if self.config.functions_are_methods() {
            if func_ctx
                .info
                .global_uses
                .iter()
                .any(|gu| gu.contains(naga::valid::GlobalUse::WRITE))
            {
                Some(ra::PtrKind::Exclusive(None))
            } else {
                Some(ra::PtrKind::Shared(None))
            }
        } else if func_ctx.info.global_variable_count() > 0 {
            unreachable!(
                "function has globals but globals are not enabled; \
                should have been rejected earlier"
            )
        } else {
            None
        };

        let use_into_for_arg = |arg: &naga::FunctionArgument| {
            matches!(
                module.types[arg.ty].inner,
                TypeInner::Scalar { .. } | TypeInner::Vector { .. }
            )
        };

        // Translate function arguments
        let mut rust_params: Vec<(ra::Pattern, ra::Type)> =
            Vec::with_capacity(func.arguments.len());
        for (index, arg) in func.arguments.iter().enumerate() {
            let argument_name =
                ra::ident(&self.names[&func_ctx.argument_key(index.try_into().unwrap())]);

            // TODO: When `TypeTranslation` actually does things, this and the return value
            // processing will need to be tweaked.
            let rust_type = if is_public_shim && use_into_for_arg(arg) {
                // Allow vectors and scalars to be converted.
                ra::Type::ImplInto(Box::new(self.type_ast(
                    module,
                    arg.ty,
                    TypeTranslation::ShaderScalar,
                )?))
            } else {
                self.type_ast(module, arg.ty, signature_type_translation)?
            };

            rust_params.push((ra::Pattern::Binding(argument_name.clone()), rust_type));
        }

        let return_type = if let Some(ref result) = func.result {
            // if let Some(ref binding) = result.binding {
            //     self.write_attributes(&map_binding_to_attribute(binding))?;
            // }
            self.type_ast(module, result.ty, signature_type_translation)?
        } else {
            ra::Type::Unit
        };

        let body = if is_public_shim {
            // Translate function call to the inner, internally-typed function.

            let mut call_args = Vec::new();
            for (index, arg) in func.arguments.iter().enumerate() {
                let argument_name =
                    ra::ident(&self.names[&func_ctx.argument_key(index.try_into().unwrap())]);
                let argument_expr = if use_into_for_arg(arg) {
                    ra::Expr::call_rt(ra::RtItem::IntoFn, [ra::Expr::Ident(argument_name.clone())])
                } else {
                    ra::Expr::Ident(argument_name.clone())
                };
                call_args.push(argument_expr);
            }

            // The final into() converts from the internal `TypeTranslation::Simd`
            // type to the public `TypeTranslation::RustScalar` type.
            // TODO: calling into as a trait method can be ambiguous
            ra::Block::expr(ra::Expr::call_rt(
                ra::RtItem::IntoFn,
                [ra::Expr::call_maybe_self(
                    self.config.functions_are_methods(),
                    format!("{FN_INTERNAL_TYPES_PREFIX}{shader_func_name}"),
                    call_args,
                )],
            ))
        } else {
            let mut body_statements = Vec::new();

            // Define function local variables
            for (handle, local) in func.local_variables.iter() {
                let local_name = ra::ident(&self.names[&func_ctx.name_key(handle)]);
                let init_expression = if let Some(init) = local.init {
                    Some(self.translate_expr(
                        init,
                        &ExpressionCtx::Function {
                            module,
                            func_ctx,
                            //module_info: info,
                        },
                    )?)
                } else {
                    None
                };

                body_statements.push(ra::Statement::Let(
                    ra::Pattern::BindingMut(local_name),
                    Some(self.type_ast(module, local.ty, TypeTranslation::Simd)?),
                    init_expression,
                ));
            }
            if !func.local_variables.is_empty() {
                body_statements.push(ra::Statement::BlankLine);
            }

            // Translate the function body (statement list)
            for sta in func.body.iter() {
                body_statements.extend(self.translate_statement(module, sta, func_ctx)?);
            }

            self.named_expressions.clear();

            ra::Block(body_statements, None)
        };

        Ok(ra::Item::Function(ra::FunctionItem {
            attributes,
            visibility,
            const_: false,
            name: rust_func_name,
            self_param,
            parameters: rust_params,
            return_type,
            body,
        }))
    }

    /// Translates the definition of the struct type referred to by `handle` in `module`.
    /// Generates a `struct` item, and a constructor function if the struct type is not
    /// dynamically sized.
    ///
    /// Use `members` as the list of `handle`'s members. (This
    /// function is usually called after matching a `TypeInner`, so
    /// the callers already have the members at hand.)
    fn translate_struct_definition(
        &self,
        module: &Module,
        struct_handle: Handle<naga::Type>,
        original_name: Option<&str>,
        members: &[naga::StructMember],
    ) -> Result<Vec<ra::Item>, Error> {
        // TODO: we will need to do custom dummy fields to ensure that vec3s have correct alignment.
        let visibility = self.visibility();
        let translated_name = self.name(&NameKey::Type(struct_handle));
        let self_ty = ra::Type::User(translated_name.clone(), ra::Generics::None);

        let mut derives: Cow<'static, [ra::Trait]> = Cow::Borrowed(&[
            ra::Trait::Clone,
            ra::Trait::Copy,
            ra::Trait::Debug,
            ra::Trait::PartialEq,
        ]);
        for effect in self.config.apply_rules(&RuleInput {
            function: None,
            r#struct: original_name,
        }) {
            if let Effect::Derive(name) = effect {
                derives.to_mut().push(ra::Trait::User(name.clone()));
            }
        }

        let struct_attributes = Vec::from_iter(
            self.translate_documentation(module, |dc| dc.types.get(&struct_handle))
                .chain([ra::Attribute::Derive(derives), ra::Attribute::ReprC]),
        );

        let mut fields: Vec<ra::Field> = Vec::with_capacity(members.len());
        let mut dyn_sized = false;
        for (field_index, (member_name, member)) in
            self.iter_struct_members(struct_handle, members).enumerate()
        {
            fields.push(ra::Field {
                attributes: Vec::from_iter(self.translate_documentation(module, |dc| {
                    dc.struct_members.get(&(struct_handle, field_index))
                })),
                visibility,
                name: member_name,
                ty: self.type_ast(module, member.ty, TypeTranslation::RustScalar)?,
            });

            if module.types[member.ty]
                .inner
                .is_dynamically_sized(&module.types)
            {
                dyn_sized = true;
            }
        }

        let mut items = vec![ra::Item::Struct(ra::StructItem {
            attributes: struct_attributes,
            visibility,
            name: translated_name.clone(),
            generics: ra::Generics::None,
            fields,
        })];

        // Constructor and Zero impl (if not dynamically sized)
        if !dyn_sized {
            let (constructor_parameters, constructor_fields, zero_fields): (
                Vec<(ra::Pattern, ra::Type)>,
                Vec<(ra::Ident, ra::Expr)>,
                Vec<(ra::Ident, ra::Expr)>,
            ) = self
                .iter_struct_members(struct_handle, members)
                .map(|(member_name, member)| -> Result<(_, _, _), Error> {
                    Ok((
                        (
                            ra::Pattern::Binding(member_name.clone()),
                            ra::Type::ImplInto(Box::new(self.type_ast(
                                module,
                                member.ty,
                                TypeTranslation::RustScalar,
                            )?)),
                        ),
                        (
                            member_name.clone(),
                            ra::Expr::call_rt(
                                ra::RtItem::IntoFn,
                                [ra::Expr::Ident(member_name.clone())],
                            ),
                        ),
                        (
                            member_name.clone(),
                            self.zero_value_ast(module, member.ty, TypeTranslation::RustScalar),
                        ),
                    ))
                })
                .collect::<Result<_, Error>>()?;

            items.extend([
                ra::Item::Impl(
                    ra::Generics::None,
                    None,
                    self_ty.clone(),
                    vec![ra::Item::Function(ra::FunctionItem {
                        attributes: vec![],
                        visibility,
                        const_: false,
                        name: ra::Ident::NEW,
                        self_param: None,
                        parameters: constructor_parameters,
                        return_type: ra::Type::Self_,
                        body: ra::Block::expr(ra::Expr::Struct(
                            ra::Type::Self_,
                            constructor_fields,
                        )),
                    })],
                ),
                ra::Item::Impl(
                    ra::Generics::None,
                    Some(ra::Trait::Zero),
                    self_ty,
                    vec![ra::Item::Const(ra::ConstItem {
                        attributes: vec![],
                        visibility: ra::Visibility::Trait,
                        name: ra::Ident::ZERO_CONST,
                        ty: ra::Type::Self_,
                        value: ra::Expr::Struct(ra::Type::Self_, zero_fields),
                    })],
                ),
            ]);
        }

        Ok(items)
    }

    fn iter_struct_members<'mem>(
        &self,
        struct_handle: Handle<naga::Type>,
        members: &'mem [naga::StructMember],
    ) -> impl Iterator<Item = (ra::Ident, &'mem naga::StructMember)> {
        members.iter().enumerate().map(move |(index, member)| {
            let name = ra::ident(
                &*self.names[&NameKey::StructMember(struct_handle, index.try_into().unwrap())],
            );
            (name, member)
        })
    }

    fn translate_block(
        &mut self,
        module: &Module,
        stmts: &[naga::Statement],
        func_ctx: &back::FunctionCtx<'_>,
    ) -> Result<ra::Block, Error> {
        Ok(ra::Block(
            self.translate_statements(module, stmts, func_ctx)?,
            None,
        ))
    }

    fn translate_statements(
        &mut self,
        module: &Module,
        stmts: &[naga::Statement],
        func_ctx: &back::FunctionCtx<'_>,
    ) -> Result<Vec<ra::Statement>, Error> {
        let mut output: Vec<ra::Statement> = Vec::with_capacity(stmts.len());
        for s in stmts {
            output.append(&mut self.translate_statement(module, s, func_ctx)?);
        }
        Ok(output)
    }

    fn translate_statement(
        &mut self,
        module: &Module,
        stmt: &naga::Statement,
        func_ctx: &back::FunctionCtx<'_>,
    ) -> Result<Vec<ra::Statement>, Error> {
        use naga::{Expression, Statement};

        let expr_ctx = &ExpressionCtx::Function {
            module,
            func_ctx,
            //module_info: info,
        };

        Ok(match *stmt {
            Statement::Emit(ref range) => {
                let mut output = Vec::new();
                for handle in range.clone() {
                    let expr_info = &func_ctx.info[handle];
                    // TODO: this naming logic originated as a copy from the WGSL backend and it is
                    // unclear what the rationale is (original comments were unclear).
                    let expr_name = if let Some(name) = func_ctx.named_expressions.get(&handle) {
                        Some(ra::ident(self.namer.call(name)))
                    } else {
                        let expr = &func_ctx.expressions[handle];
                        let min_ref_count = expr.bake_ref_count();
                        // Forcefully creating baking expressions in some cases to help with readability
                        let required_baking_expr = matches!(
                            *expr,
                            Expression::ImageLoad { .. }
                                | Expression::ImageQuery { .. }
                                | Expression::ImageSample { .. }
                        );
                        if min_ref_count <= expr_info.ref_count || required_baking_expr {
                            Some(ra::Ident::gensym(handle))
                        } else {
                            None
                        }
                    };

                    if let Some(name) = expr_name {
                        output.push(self.let_ast(
                            module,
                            handle,
                            func_ctx,
                            name.clone(),
                            self.translate_expr(handle, expr_ctx)?,
                        )?);
                        self.named_expressions.insert(handle, name);
                    }
                }
                output
            }
            Statement::If {
                condition,
                ref accept,
                ref reject,
            } => {
                vec![ra::Statement::If(
                    Box::new(ra::Expr::call_rt(
                        ra::RtItem::ScalarIntoBranchCondition,
                        [self.translate_expr(condition, expr_ctx)?],
                    )),
                    self.translate_block(module, accept, func_ctx)?,
                    self.translate_block(module, reject, func_ctx)?,
                )]
            }
            Statement::Return { value } => {
                vec![ra::Statement::Return(
                    value
                        .map(|v| self.translate_expr(v, expr_ctx))
                        .transpose()?,
                )]
            }
            Statement::Kill => vec![ra::Statement::Expr(ra::Expr::call_rt(
                ra::RtItem::DiscardFn,
                [],
            ))],
            Statement::Store { pointer, value } => {
                vec![self.translate_store_statement(expr_ctx, pointer, value)?]
            }
            Statement::Call {
                function,
                ref arguments,
                result,
            } => {
                let func_name = &self.names[&NameKey::Function(function)];
                let rust_func_name = format!("{FN_INTERNAL_TYPES_PREFIX}{func_name}");
                let rust_args = self.translate_exprs(expr_ctx, arguments.iter().copied())?;

                let translated_call_expr = ra::Expr::call_maybe_self(
                    self.config.functions_are_methods(),
                    Cow::Owned(rust_func_name),
                    rust_args,
                );

                // If the result is used, give it a name (`let _e10 = `).
                if let Some(result_expr) = result {
                    let name = ra::Ident::gensym(result_expr);
                    self.named_expressions.insert(result_expr, name.clone());
                    vec![self.let_ast(module, result_expr, func_ctx, name, translated_call_expr)?]
                } else {
                    vec![ra::Statement::Expr(translated_call_expr)]
                }
            }
            Statement::Atomic { .. } => vec![self.unimplemented_stmt("atomic operations")?],
            Statement::ImageAtomic { .. } => {
                vec![self.unimplemented_stmt("atomic texture operations")?]
            }
            Statement::WorkGroupUniformLoad { .. } => {
                todo!("Statement::WorkGroupUniformLoad");
            }
            Statement::ImageStore { .. } => vec![self.unimplemented_stmt("textureStore")?],
            Statement::Block(ref block) => {
                vec![ra::Statement::Block(
                    None, // no label
                    self.translate_block(module, block, func_ctx)?,
                )]
            }
            Statement::Switch {
                selector,
                ref cases,
            } => {
                // Generate each arm, collapsing empty fall-through into a single arm.
                let mut arms: Vec<ra::Arm> = Vec::with_capacity(cases.len());
                let mut previous_case_was_fall_through = false;
                for case in cases {
                    let &naga::SwitchCase {
                        value,
                        ref body,
                        fall_through,
                    } = case;
                    if fall_through && !body.is_empty() {
                        // TODO
                        return Ok(vec![self.unimplemented_stmt(
                            "switch case with statements and fall-through",
                        )?]);
                    }

                    let pattern = match value {
                        naga::SwitchValue::I32(value) => ra::Pattern::LitI32(value),
                        naga::SwitchValue::U32(value) => ra::Pattern::LitU32(value),
                        naga::SwitchValue::Default => ra::Pattern::Wildcard,
                    };

                    let translated_body = self.translate_block(module, body, func_ctx)?;

                    if previous_case_was_fall_through {
                        let existing_arm = arms.last_mut().unwrap();
                        existing_arm.pattern_alternatives.push(pattern);
                        existing_arm.body.0.extend(translated_body.0);
                    } else {
                        arms.push(ra::Arm {
                            pattern_alternatives: vec![pattern],
                            body: translated_body,
                        });
                    }

                    previous_case_was_fall_through = case.fall_through;
                }

                vec![ra::Statement::Match(
                    Box::new(ra::Expr::call_rt(
                        ra::RtItem::ScalarIntoInner,
                        [self.translate_expr(selector, expr_ctx)?],
                    )),
                    arms,
                )]
            }
            Statement::Loop {
                ref body,
                ref continuing,
                break_if,
            } => {
                let mut rust_loop_body = Vec::with_capacity(3);

                rust_loop_body.push(ra::Statement::Block(
                    Some(ra::Label::CONTINUE),
                    self.translate_block(module, body, func_ctx)?,
                ));

                // continuing block is the target of a Naga "continue", so it is outside the
                // labeled block `'naga_continue: { ...body... }`.
                rust_loop_body
                    .append(&mut self.translate_statements(module, continuing, func_ctx)?);

                if let Some(break_if) = break_if {
                    rust_loop_body.push(ra::Statement::If(
                        Box::new(ra::Expr::call_rt(
                            ra::RtItem::ScalarIntoBranchCondition,
                            [self.translate_expr(break_if, expr_ctx)?],
                        )),
                        ra::Block(vec![ra::Statement::Break(Some(ra::Label::BREAK))], None),
                        ra::Block(vec![], None),
                    ));
                }

                vec![ra::Statement::Loop(
                    ra::Label::BREAK,
                    ra::Block(rust_loop_body, None),
                )]
            }
            Statement::Break => vec![ra::Statement::Break(Some(ra::Label::BREAK))],
            Statement::Continue => vec![ra::Statement::Break(Some(ra::Label::CONTINUE))],

            Statement::ControlBarrier(_) | Statement::MemoryBarrier(_) => {
                vec![self.unimplemented_stmt("barriers")?]
            }
            Statement::RayQuery { .. }
            | Statement::RayPipelineFunction(_)
            | Statement::HitObject { .. } => {
                vec![self.unimplemented_stmt("raytracing")?]
            }
            Statement::SubgroupBallot { .. }
            | Statement::SubgroupCollectiveOperation { .. }
            | Statement::SubgroupGather { .. }
            | Statement::SubgroupBallotFindBit { .. } => {
                vec![self.unimplemented_stmt("workgroup operations")?]
            }
            Statement::CooperativeStore { .. } => {
                vec![self.unimplemented_stmt("cooperative store")?]
            }
            Statement::DebugPrintf {
                format: ref printf_format_string,
                ref arguments,
            } => {
                let (rust_format_string, parameter_count) =
                    self.translate_format_string(printf_format_string)?;

                // This should only possibly fail if we have a mismatch between Naga’s
                // interpretation and ours. If that happens, better to explain the
                // problem than to generate invalid Rust.
                assert_eq!(
                    parameter_count,
                    arguments.len(),
                    "printf argument count mismatch"
                );

                let arguments = self.translate_exprs(expr_ctx, arguments.iter().copied())?;

                let statement =
                    if let Some(destination) = &self.config.debug_printf_destination_macro {
                        ra::Statement::Expr(ra::Expr::FormatLikeMacro {
                            macro_path: ra::FormatMacro::User(<String as From<&str>>::from(
                                destination,
                            )),
                            format_string: rust_format_string,
                            arguments,
                        })
                    } else {
                        // If there is no debug printf destination, still generate a
                        // `format_args!()` call. This ensures that turning on debug printf
                        // cannot cause additional errors that would not have been detected.
                        // We could remove this once we are more confident in the translation
                        // being correct in all cases.
                        ra::Statement::Let(
                            ra::Pattern::Wildcard,
                            None,
                            Some(ra::Expr::FormatLikeMacro {
                                macro_path: ra::FormatMacro::FormatArgs,
                                format_string: rust_format_string,
                                arguments,
                            }),
                        )
                    };

                vec![statement]
            }
        })
    }

    /// Translate a statement which assigns `value_expr` to `*pointer`.
    ///
    /// This is a helper for [`Self::translate_statement()`], broken out because not all pointers
    /// will correspond to single Rust places of the correct type; sometimes we need to use setter
    /// functions, so this becomes potentially very complex.
    fn translate_store_statement(
        &mut self,
        expr_ctx: &ExpressionCtx<'_>,
        pointer: Handle<Expression>,
        value_expr: Handle<Expression>,
    ) -> Result<ra::Statement, Error> {
        let pointer_type: &TypeInner = expr_ctx.resolve_type(pointer);
        let pointer_base_type = pointer_type
            .pointer_base_type()
            .expect("Store statement’s pointer's type not a pointer type");

        // Note: `pointer_expr` is an expression that *in the Naga IR* has a pointer type,
        // but does not necessarily translate to a Rust pointer.
        let pointer_expr = &expr_ctx.expressions()[pointer];

        if let TypeInner::Atomic(_) = pointer_base_type.inner_with(expr_ctx.types()) {
            // Atomic operations are currently unsupported.
            // When they *are* supported, they will be distinct because per Rust mutability rules,
            // we don’t need to obtain a mutable place, so it will suffice to just evaluate the
            // pointer expression and call an atomic operation function on it.
            return self.unimplemented_stmt("atomic operations");
        }

        if let Expression::AccessIndex { base, index } = *pointer_expr {
            let access_base_type = expr_ctx.resolve_type(base);
            let access_pointer_base_type = access_base_type
                .pointer_base_type()
                .expect("Store statement’s access expression's base type not a pointer type");

            // Decide whether to use an accessor function instead of an assignment.
            if let TypeInner::Vector { .. } = access_pointer_base_type.inner_with(expr_ctx.types())
            {
                return Ok(ra::Statement::Expr(ra::Expr::Method(
                    Box::new(self.expr_ast_with_indirection(base, expr_ctx, Indirection::Place)?),
                    Cow::Owned(format!("set_{}", back::COMPONENTS[index as usize])),
                    vec![self.translate_expr(value_expr, expr_ctx)?],
                )));
            }
        }

        // Fallthrough: Use Rust assignment.

        // The fields of aggregates are (currently) translated as `TypeTranslation::RustScalar`.
        // Therefore, if we are storing to a member of a struct, we need to insert a conversion.
        // TODO: this should be factored out into a general function for converting
        // between TypeTranslations.
        let value_expr = match TypeTranslation::from(pointer_type.pointer_space().unwrap()) {
            TypeTranslation::RustScalar => ra::Expr::call_rt(
                ra::RtItem::ScalarIntoInner,
                [self.translate_expr(value_expr, expr_ctx)?],
            ),
            TypeTranslation::ShaderScalar | TypeTranslation::Simd => {
                // No unwrapping
                self.translate_expr(value_expr, expr_ctx)?
            }
        };

        Ok(ra::Statement::Assign(
            self.expr_ast_with_indirection(pointer, expr_ctx, Indirection::Place)?,
            value_expr,
        ))
    }

    /// Build a `let` statement. Helper for statement processing.
    fn let_ast(
        &self,
        module: &Module,
        handle: Handle<Expression>,
        func_ctx: &back::FunctionCtx<'_>,
        name: ra::Ident,
        expr: ra::Expr,
    ) -> Result<ra::Statement, Error> {
        let rust_ty = if self.config.flags.contains(WriterFlags::EXPLICIT_TYPES) {
            Some(match func_ctx.info[handle].ty {
                proc::TypeResolution::Handle(ty_handle) => {
                    self.type_ast(module, ty_handle, TypeTranslation::Simd)?
                }
                proc::TypeResolution::Value(ref inner) => {
                    self.type_ast_inner(module, inner, TypeTranslation::Simd)?
                }
            })
        } else {
            None
        };

        Ok(ra::Statement::Let(
            ra::Pattern::Binding(name),
            rust_ty,
            Some(expr),
        ))
    }

    /// Translate `expr` to Rust.
    ///
    /// See `expr_ast_with_indirection` for details.
    fn translate_expr(
        &self,
        expr: Handle<Expression>,
        expr_ctx: &ExpressionCtx<'_>,
    ) -> Result<ra::Expr, Error> {
        self.expr_ast_with_indirection(expr, expr_ctx, Indirection::Ordinary)
    }

    /// Translate multiple expressions.
    fn translate_exprs(
        &self,
        expr_ctx: &ExpressionCtx<'_>,
        exprs: impl IntoIterator<Item = Handle<Expression>>,
    ) -> Result<Vec<ra::Expr>, Error> {
        exprs
            .into_iter()
            .map(|expr| self.translate_expr(expr, expr_ctx))
            .collect()
    }

    /// Translate `expr` to Rust with the requested indirection.
    ///
    /// The `requested` argument indicates how the produced Rust expression’s type should relate
    /// to the Naga type of the input expression. See [`Indirection`]’s documentation for details.
    fn expr_ast_with_indirection(
        &self,
        expr: Handle<Expression>,
        expr_ctx: &ExpressionCtx<'_>,
        requested: Indirection,
    ) -> Result<ra::Expr, Error> {
        // If the plain form of the expression is not what we need, emit the
        // operator necessary to correct that.
        let (plain_expr, plain): (ra::Expr, Indirection) =
            self.expr_ast_plain_form(expr, expr_ctx)?;
        Ok(match (requested, plain) {
            // The plain form expression will be a place.
            // Convert it to a reference to match the Naga pointer type.
            //
            // Or, the plain form expression will be a Rust value that we want to take by
            // reference (currently, a texture handle; in the future, buffers too).
            //
            // TODO: We need to choose which borrow operator to use.
            (Indirection::Ordinary, Indirection::Place)
            | (Indirection::Ref, Indirection::Ordinary) => {
                ra::Expr::Borrow(ra::PtrKind::Shared(None), Box::new(plain_expr))
            }

            // The plain form expression will be a pointer, but the caller wants its pointee.
            // Insert a dereference operator.
            (Indirection::Place, Indirection::Ordinary)
            | (Indirection::Ordinary, Indirection::Ref) => ra::Expr::Deref(Box::new(plain_expr)),

            // Matches.
            (Indirection::Place, Indirection::Place)
            | (Indirection::Ordinary, Indirection::Ordinary)
            | (Indirection::Ref, Indirection::Ref) => plain_expr,

            (Indirection::Ref, Indirection::Place) | (Indirection::Place, Indirection::Ref) => {
                unreachable!("multi-level ref/deref")
            }
        })
    }

    /// Translates to the 'plain form' of `expr`.
    ///
    /// An expression's 'plain form' is the shortest rendition of that
    /// expression's meaning into Rust, lacking `&` or `*` operators.
    /// Therefore, it may not have a type which matches the Naga IR expression
    /// type (because Naga does not have places, only pointers and non-pointer values).
    ///
    /// When it does not match, this is indicated by the second part of the return value.
    /// It is the caller’s responsibility to adapt as needed, usually via
    /// [`Self::expr_ast_with_indirection()`].
    ///
    /// The return type of the written expression always follows [`TypeTranslation::Simd`] form.
    /// (We will need to refine that later.)
    fn expr_ast_plain_form(
        &self,
        expr: Handle<Expression>,
        expr_ctx: &ExpressionCtx<'_>,
    ) -> Result<(ra::Expr, Indirection), Error> {
        if let Some(name) = self.named_expressions.get(&expr) {
            return Ok((ra::Expr::Ident(name.clone()), Indirection::Ordinary));
        }

        let expression = &expr_ctx.expressions()[expr];
        let module = expr_ctx.module();

        // How the indirection of the expression we produce relates to the indirection expected
        // in the Naga IR. In particular, the below `match` will reset this to `Indirection::Place`
        // whenever we produce a Rust expression that is a Rust place, in a case where the Naga IR
        // is expecting the expression to yield a pointer value.
        let mut indirection = Indirection::Ordinary;

        let rust_expr = match *expression {
            Expression::Literal(literal) => {
                let rust_literal = match literal {
                    // TODO: Should we use the `half` library for f16 support at run time
                    // instead of only allowing it as a Rust unstable feature?
                    naga::Literal::F16(value) => ra::Expr::LitF16(value),
                    naga::Literal::F32(value) => ra::Expr::LitF32(value),
                    naga::Literal::U16(value) => ra::Expr::LitU16(value),
                    naga::Literal::U32(value) => ra::Expr::LitU32(value),
                    naga::Literal::I16(value) => ra::Expr::LitI16(value),
                    naga::Literal::I32(value) => ra::Expr::LitI32(value),
                    naga::Literal::Bool(value) => ra::Expr::LitBool(value),
                    naga::Literal::F64(value) => ra::Expr::LitF64(value),
                    naga::Literal::I64(value) => ra::Expr::LitI64(value),
                    naga::Literal::U64(value) => ra::Expr::LitU64(value),
                    naga::Literal::AbstractInt(_) | naga::Literal::AbstractFloat(_) => {
                        unreachable!(
                            "abstract types should not appear in IR presented to backends"
                        );
                    }
                };
                ra::Expr::call_rt(ra::RtItem::Scalar, [rust_literal])
            }
            Expression::Constant(handle) => {
                let constant = &module.constants[handle];
                if constant.name.is_some() {
                    ra::Expr::Ident(self.name(&NameKey::Constant(handle)))
                } else {
                    // TODO: should we use a `const` block to ensure compile time evaluation?
                    self.translate_expr(constant.init, expr_ctx)?
                }
            }
            Expression::Override(handle) => {
                let r#override = &module.overrides[handle];
                if r#override.name.is_some() {
                    ra::Expr::Ident(self.name(&NameKey::Override(handle)))
                } else if let Some(initializer) = r#override.init {
                    // TODO: should we use a `const` block to ensure compile time evaluation?
                    self.translate_expr(initializer, expr_ctx)?
                } else {
                    self.unimplemented_expr("override declarations without initializers")?
                }
            }
            Expression::ZeroValue(ty) => self.zero_value_ast(module, ty, TypeTranslation::Simd),
            Expression::Compose { ty, ref components } => {
                self.constructor_expression_ast(ty, components, expr_ctx)?
            }
            Expression::Splat { size, value } => ra::Expr::call_rt(
                ra::RtItem::SplatFromScalar(size),
                [self.translate_expr(value, expr_ctx)?],
            ),
            Expression::FunctionArgument(pos) => {
                let name_key = expr_ctx.expect_func_ctx().argument_key(pos);
                ra::Expr::Ident(self.name(&name_key))
            }
            Expression::Binary { op, left, right } => match BinOpClassified::from(op) {
                BinOpClassified::Vectorizable(_) => ra::Expr::BinOp(
                    Box::new(self.translate_expr(left, expr_ctx)?),
                    op,
                    Box::new(self.translate_expr(right, expr_ctx)?),
                ),
                BinOpClassified::ScalarBool(bop) => ra::Expr::Method(
                    Box::new(self.translate_expr(left, expr_ctx)?),
                    Cow::Borrowed(bop.to_vector_method()),
                    vec![self.translate_expr(right, expr_ctx)?],
                ),
                BinOpClassified::ShortCircuit(_bop) => {
                    // The ".0"s are for unwrapping the input `Scalar`s
                    // TODO: when we support SIMD this will need to change completely
                    ra::Expr::call_rt(
                        ra::RtItem::Scalar,
                        vec![ra::Expr::BinOp(
                            Box::new(ra::Expr::TupleField(
                                Box::new(self.translate_expr(left, expr_ctx)?),
                                0,
                            )),
                            op,
                            Box::new(ra::Expr::TupleField(
                                Box::new(self.translate_expr(right, expr_ctx)?),
                                0,
                            )),
                        )],
                    )
                }
            },
            Expression::Access { base, index } => {
                // In the Naga IR, `Access` and `AccessIndex` pass through the pointer-ness of
                // their `base` value, but in Rust, the result of `container[index]` is always
                // a place, so we need to report `Indirection::Place` to counteract that.
                let base_ty = expr_ctx.resolve_type(base);
                if let TypeInner::Pointer { .. } | TypeInner::ValuePointer { .. } = base_ty {
                    indirection = Indirection::Place;
                }

                // TODO: when we support SIMD, this will need to change to not be a single indexing
                // expression but a scatter/gather operation which isn’t a Rust place.
                ra::Expr::Index(
                    Box::new(self.expr_ast_with_indirection(base, expr_ctx, indirection)?),
                    Box::new(ra::Expr::call_rt(
                        ra::RtItem::ScalarIntoArrayIndex,
                        [self.translate_expr(index, expr_ctx)?],
                    )),
                )
            }
            Expression::AccessIndex { base, index } => {
                let result_ty = expr_ctx.resolve_type(expr);

                let base_ty_res = &expr_ctx.expect_func_ctx().info[base].ty;
                let base_ty_resolved = base_ty_res.inner_with(&module.types);

                // TODO: address space should be used but isn’t; see below.
                let _address_space_of_data = if let TypeInner::Pointer { space, .. }
                | TypeInner::ValuePointer { space, .. } =
                    *base_ty_resolved
                {
                    // In the Naga IR, `Access` and `AccessIndex` pass through the pointer-ness of
                    // their `base` value, but in Rust, the result of `container[index]` is always
                    // a place, so we need to report `Indirection::Place` to counteract that.
                    indirection = Indirection::Place;

                    space
                } else {
                    // If base isn’t a pointer, then it must be a function local value.
                    naga::AddressSpace::Function
                };

                // Find the type of container we are accessing, looking past the pointer if there
                // is one.
                let (base_container_ty_handle, base_container_ty_resolved, base_is_pointer) =
                    match *base_ty_resolved {
                        TypeInner::Pointer { base, space: _ } => {
                            (Some(base), &module.types[base].inner, true)
                        }
                        _ => (base_ty_res.handle(), base_ty_resolved, false),
                    };

                let access_expr_without_conversion = match *base_container_ty_resolved {
                    TypeInner::Vector { .. } => ra::Expr::Method(
                        Box::new(self.expr_ast_with_indirection(base, expr_ctx, indirection)?),
                        Cow::Borrowed(["x", "y", "z", "w"][index as usize]),
                        vec![],
                    ),
                    TypeInner::Matrix { .. }
                    | TypeInner::Array { .. }
                    | TypeInner::BindingArray { .. }
                    | TypeInner::ValuePointer { .. } => ra::Expr::Index(
                        Box::new(self.expr_ast_with_indirection(base, expr_ctx, indirection)?),
                        Box::new(ra::Expr::LitUsize(index)),
                    ),

                    TypeInner::Struct { .. } => {
                        // This will never panic in case the type is a `Struct`; this is not so
                        // for other types, so we can only check while inside this match arm
                        let ty = base_container_ty_handle.unwrap();
                        ra::Expr::NamedField(
                            Box::new(self.expr_ast_with_indirection(
                                base,
                                expr_ctx,
                                indirection,
                            )?),
                            self.name(&NameKey::StructMember(ty, index)),
                        )
                    }
                    ref other => unreachable!("cannot index into a {other:?}"),
                };

                // Wrap the expression to convert the type as needed.
                //
                // TODO: This is a horrible "make the tests pass" kludge which should be
                // replaced with more general implementation of conversion between different
                // `TypeTranslation`s (struct contents are `TypeTranslation::RustScalar`
                // and our result needs to be `TypeTranslation::Simd`).
                //
                // That is, this `match` should be matching a pair of `TypeTranslation`s
                // rather than the container type.
                // let type_translation_of_data = TypeTranslation::from(address_space_of_data);
                match *base_container_ty_resolved {
                    TypeInner::Struct { .. } => {
                        let element_type_is_scalar = if base_is_pointer {
                            // In Naga IR, if the base is a pointer type then so is the result.
                            result_ty.pointer_base_type().is_some_and(|res| {
                                matches!(res.inner_with(&module.types), TypeInner::Scalar(_))
                            })
                        } else {
                            matches!(result_ty, TypeInner::Scalar(_))
                        };
                        if element_type_is_scalar {
                            ra::Expr::call_rt(ra::RtItem::Scalar, [access_expr_without_conversion])
                        } else {
                            access_expr_without_conversion
                        }
                    }
                    _ => access_expr_without_conversion,
                }
            }
            Expression::ImageSample { .. } => {
                self.unimplemented_expr("texture sampling (other than textureLoad)")?
            }
            Expression::ImageQuery { image, query } => {
                let image_expr =
                    self.expr_ast_with_indirection(image, expr_ctx, Indirection::Ref)?;
                match query {
                    naga::ImageQuery::Size { level } => ra::Expr::call_rt(
                        ra::RtItem::TextureDimensions,
                        [
                            image_expr,
                            if let Some(level) = level {
                                ra::Expr::call_rt(
                                    ra::RtItem::ScalarIntoInner,
                                    [self.translate_expr(level, expr_ctx)?],
                                )
                            } else {
                                ra::Expr::LitI32(0)
                            },
                        ],
                    ),
                    naga::ImageQuery::NumLevels => ra::Expr::call_rt(
                        ra::RtItem::TextureNzToScalar,
                        [ra::Expr::call_rt(
                            ra::RtItem::TextureNumLevels,
                            [image_expr],
                        )],
                    ),
                    naga::ImageQuery::NumLayers => ra::Expr::call_rt(
                        ra::RtItem::TextureNzToScalar,
                        [ra::Expr::call_rt(
                            ra::RtItem::TextureNumLayers,
                            [image_expr],
                        )],
                    ),
                    naga::ImageQuery::NumSamples => ra::Expr::call_rt(
                        ra::RtItem::TextureNzToScalar,
                        [ra::Expr::call_rt(
                            ra::RtItem::TextureNumSamples,
                            [image_expr],
                        )],
                    ),
                }
            }
            Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => ra::Expr::call_rt(
                ra::RtItem::TextureLoad,
                [
                    self.expr_ast_with_indirection(image, expr_ctx, Indirection::Ref)?,
                    // `Expression::ImageLoad` documentation claims that `coordinate` always
                    // has `Sint` component type, but the WGSL frontend may produce `Uint` and
                    // validation does not reject this.
                    //
                    // Per open issue <https://github.com/gfx-rs/wgpu/issues/9978>, this will
                    // probably be resolved in favor of changing the documentation rather than
                    // tightening input.
                    //
                    // Therefore, in order to give the runtime consistent types, we insert a
                    // cast to `i32` as needed. An alternative would be to have the runtime
                    // accept either type, but that requires introducing a new trait or two and
                    // isn’t clearly simpler than this approach.
                    {
                        let coordinate_expr_without_conversion =
                            self.translate_expr(coordinate, expr_ctx)?;
                        match expr_ctx.resolve_type(coordinate) {
                            TypeInner::Scalar(naga::Scalar::U32)
                            | TypeInner::Vector {
                                size: _,
                                scalar: naga::Scalar::U32,
                            } => ra::Expr::Method(
                                Box::new(coordinate_expr_without_conversion),
                                Cow::Borrowed("cast_elem_as_i32"),
                                vec![],
                            ),
                            TypeInner::Scalar(naga::Scalar::I32)
                            | TypeInner::Vector {
                                size: _,
                                scalar: naga::Scalar::I32,
                            } => coordinate_expr_without_conversion,
                            ty => panic!("unhandled texture coordinate type {ty:?}"),
                        }
                    },
                    if let Some(array_index) = array_index {
                        ra::Expr::call_rt(
                            ra::RtItem::ScalarIntoInner,
                            [self.translate_expr(array_index, expr_ctx)?],
                        )
                    } else {
                        ra::Expr::LitI32(0)
                    },
                    if let Some(sample) = sample {
                        ra::Expr::call_rt(
                            ra::RtItem::ScalarIntoInner,
                            [self.translate_expr(sample, expr_ctx)?],
                        )
                    } else {
                        ra::Expr::LitI32(0)
                    },
                    if let Some(level) = level {
                        ra::Expr::call_rt(
                            ra::RtItem::ScalarIntoInner,
                            [self.translate_expr(level, expr_ctx)?],
                        )
                    } else {
                        ra::Expr::LitI32(0)
                    },
                ],
            ),
            Expression::GlobalVariable(handle) => {
                let global = &module.global_variables[handle];

                // The indirection varies depending on the address space and type of the global.
                indirection = GlobalTranslation::get(module, global).global_expr_indirection;

                ra::Expr::NamedField(
                    Box::new(self.global_field_access_expr(module, global)),
                    self.name(&NameKey::GlobalVariable(handle)),
                )
            }

            Expression::As {
                expr,
                target:
                    naga::Scalar {
                        kind: to_kind,
                        width: to_width,
                    },
            } => {
                use naga::ScalarKind as Sk;
                use naga::TypeInner as Ti;

                let input_type = expr_ctx.resolve_type(expr);
                let rust_expr = self.translate_expr(expr, expr_ctx)?;

                match (input_type, to_kind, to_width) {
                    (Ti::Vector { size: _, scalar: _ } | Ti::Scalar(_), to_kind, to_width) => {
                        ra::Expr::Method(
                            Box::new(rust_expr),
                            Cow::Borrowed(match (to_kind, to_width) {
                                (Sk::Sint, 4) => "cast_elem_as_i32",
                                (Sk::Sint, 8) => "cast_elem_as_i64",
                                (Sk::Uint, 4) => "cast_elem_as_u32",
                                (Sk::Uint, 8) => "cast_elem_as_u64",
                                (Sk::Float, 4) => "cast_elem_as_f32",
                                (Sk::Float, 8) => "cast_elem_as_f64",
                                _ => panic!(
                                    "unimplemented cast of vector \
                                    to kind {to_kind:?} width {to_width:?}"
                                ),
                            }),
                            vec![],
                        )
                    }
                    _ => panic!(
                        "unimplemented cast {input_type:?} to kind {to_kind:?} width {to_width:?}"
                    ),
                }
            }
            Expression::Bitcast { .. } => self.unimplemented_expr("bitcast")?,
            Expression::Load { pointer } => {
                self.expr_ast_with_indirection(pointer, expr_ctx, Indirection::Place)?
            }
            Expression::LocalVariable(handle) => {
                // In Naga, a `LocalVariable(x)` expression produces a pointer,
                // but our plain form is a variable name `x`,
                // which means the caller must reference it if desired.
                indirection = Indirection::Place;

                ra::Expr::Ident(self.name(&expr_ctx.expect_func_ctx().name_key(handle)))
            }
            Expression::ArrayLength(expr) => ra::Expr::call_rt(
                ra::RtItem::ArrayLengthFn,
                [self.expr_ast_with_indirection(expr, expr_ctx, Indirection::Ref)?],
            ),

            Expression::Math {
                fun,
                arg: first_arg,
                arg1,
                arg2,
                arg3,
            } => {
                // Collect the types of the arguments, so that we can resolve overloads that can’t
                // be resolved just by the first argument being used as a method receiver.
                let types: ArrayVec<&TypeInner, 4> = ArrayVec::from_iter(
                    [Some(first_arg), arg1, arg2, arg3]
                        .into_iter()
                        .flatten()
                        .map(|arg| expr_ctx.resolve_type(arg)),
                );

                ra::Expr::Method(
                    Box::new(self.translate_expr(first_arg, expr_ctx)?),
                    Cow::Borrowed(conv::math_function_to_method(fun, &types)),
                    self.translate_exprs(
                        expr_ctx,
                        [arg1, arg2, arg3].into_iter().flatten(), // flatten options into nonexistence
                    )?,
                )
            }

            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let swizzle_method = String::from_iter(
                    pattern[..size as usize]
                        .iter()
                        .map(|&component| back::COMPONENTS[component as usize]),
                );
                ra::Expr::Method(
                    Box::new(self.translate_expr(vector, expr_ctx)?),
                    Cow::Owned(swizzle_method),
                    vec![],
                )
            }
            Expression::Unary { op, expr } => {
                let ctor = match op {
                    naga::UnaryOperator::Negate => ra::Expr::Negate,
                    naga::UnaryOperator::LogicalNot => ra::Expr::Not,
                    naga::UnaryOperator::BitwiseNot => ra::Expr::Not,
                };
                ctor(Box::new(self.translate_expr(expr, expr_ctx)?))
            }

            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let cond_ty = expr_ctx.resolve_type(condition);
                // Calls {vector type}::select() method
                ra::Expr::Method(
                    Box::new(self.translate_expr(reject, expr_ctx)?),
                    match cond_ty {
                        TypeInner::Scalar(naga::Scalar {
                            kind: naga::ScalarKind::Bool,
                            width: _,
                        }) => Cow::Borrowed("select_s"),
                        TypeInner::Vector {
                            scalar:
                                naga::Scalar {
                                    kind: naga::ScalarKind::Bool,
                                    width: _,
                                },
                            ..
                        } => Cow::Borrowed("select_v"),
                        _ => {
                            return Err(Error::Unimplemented(String::from(
                                "unrecognized overload of naga::Expression::Select",
                            )));
                        }
                    },
                    vec![
                        self.translate_expr(accept, expr_ctx)?,
                        self.translate_expr(condition, expr_ctx)?,
                    ],
                )
            }
            Expression::Derivative { .. } => self.unimplemented_expr("derivatives")?,
            Expression::Relational { fun, argument } => {
                use naga::RelationalFunction as Rf;

                match fun {
                    Rf::All => ra::Expr::Method(
                        Box::new(self.translate_expr(argument, expr_ctx)?),
                        Cow::Borrowed("all"),
                        vec![],
                    ),
                    Rf::Any => ra::Expr::Method(
                        Box::new(self.translate_expr(argument, expr_ctx)?),
                        Cow::Borrowed("any"),
                        vec![],
                    ),
                    Rf::IsNan => self.unimplemented_expr("IsNan")?,
                    Rf::IsInf => self.unimplemented_expr("IsInf")?,
                }
            }
            Expression::RayQueryGetIntersection { .. }
            | Expression::RayQueryVertexPositions { .. }
            | Expression::HitObjectQuery { .. }
            | Expression::CooperativeLoad { .. }
            | Expression::CooperativeMultiplyAdd { .. } => unreachable!("unsupported feature"),
            //
            Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::RayQueryProceedResult
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. } => {
                unreachable!("nothing to do here, since call expression already cached")
            }
        };

        Ok((rust_expr, indirection))
    }

    /// Translates [`Expression::Compose`].
    /// Examines the type to write an appropriate constructor or literal expression for it.
    ///
    /// We do not delegate to a library trait for this because the construction
    /// must be const-compatible.
    fn constructor_expression_ast(
        &self,
        ty: Handle<naga::Type>,
        components: &[Handle<Expression>],
        expr_ctx: &ExpressionCtx<'_>,
    ) -> Result<ra::Expr, Error> {
        use naga::VectorSize::{Bi, Quad, Tri};

        let translated_components = components
            .iter()
            .map(|&component| self.translate_expr(component, expr_ctx))
            .collect::<Result<Vec<ra::Expr>, Error>>()?;

        let ctor_name: &'static str = match expr_ctx.types()[ty].inner {
            TypeInner::Vector { size, scalar: _ } => {
                // Vectors may be constructed by a collection of scalars and vectors which in
                // total have the required component count.

                let arg_sizes: ArrayVec<u8, 4> = components
                    .iter()
                    .map(|&component_expr| match *expr_ctx.resolve_type(component_expr) {
                        TypeInner::Scalar(_) => 1,
                        TypeInner::Vector { size, .. } => size as u8,
                        ref t => unreachable!(
                            "vector constructor argument should be a scalar or vector, not {t:?}"
                        ),
                    })
                    .collect();

                match (size, &*arg_sizes) {
                    (Bi, [1, 1]) => "from_scalars",
                    (Bi, [2]) => "from",
                    (Tri, [1, 1, 1]) => "from_scalars",
                    (Tri, [1, 2]) => "new_12",
                    (Tri, [2, 1]) => "new_21",
                    (Quad, [1, 1, 1, 1]) => "from_scalars",
                    (Quad, [1, 1, 2]) => "new_112",
                    (Quad, [1, 2, 1]) => "new_121",
                    (Quad, [2, 1, 1]) => "new_211",
                    (Quad, [2, 2]) => "new_22",
                    (Quad, [1, 3]) => "new_13",
                    (Quad, [3, 1]) => "new_31",
                    (Quad, [4]) => "from",
                    _ => unreachable!("vector constructor given too many components {arg_sizes:?}"),
                }
            }

            TypeInner::Array {
                base: _,
                size,
                stride: _,
            } => {
                assert!(matches!(size, naga::ArraySize::Constant(_)));
                return Ok(ra::Expr::Array(translated_components));
            }

            // Fallback: Assume that a suitable `T::new()` associated function
            // exists.
            _ => "new",
        };

        Ok(ra::Expr::Call(
            Box::new(ra::Expr::QualifiedPath(
                self.type_ast(expr_ctx.module(), ty, TypeTranslation::Simd)?,
                ctor_name,
            )),
            translated_components,
        ))
    }

    /// Translate the gtiven `type_handle` to [`ra::Type`] format.
    ///
    /// The form a type takes depends on the address space in which the value of that type lives,
    /// as well as the configuration.
    pub(super) fn type_ast(
        &self,
        module: &Module,
        type_handle: Handle<naga::Type>,
        type_translation: TypeTranslation,
    ) -> Result<ra::Type, Error> {
        match module.types[type_handle].inner {
            // TODO: we need to generate SIMD-valued versions of (some) structs
            TypeInner::Struct { .. } => Ok(ra::Type::User(
                self.name(&NameKey::Type(type_handle)),
                ra::Generics::None,
            )),
            ref other => self.type_ast_inner(module, other, type_translation),
        }
    }

    fn type_ast_inner(
        &self,
        module: &Module,
        inner: &TypeInner,
        type_translation: TypeTranslation,
    ) -> Result<ra::Type, Error> {
        let simd = self.config.flags.contains(WriterFlags::SIMD);

        // Translation of a single `Scalar` when we don’t have a `RustScalar` special case.
        let translate_scalar_no_rust = |scalar: naga::Scalar| -> Result<ra::ScalarOrSimd, Error> {
            let lanes = match (type_translation, simd) {
                (TypeTranslation::Simd, true) => ra::Lanes::Four,
                _ => ra::Lanes::One,
            };
            Ok(ra::ScalarOrSimd {
                lanes,
                scalar: scalar.try_into()?,
            })
        };

        Ok(match *inner {
            TypeInner::Vector { size, scalar } => {
                ra::Type::RtGen(ra::RtGen::vector(size), translate_scalar_no_rust(scalar)?)
            }
            TypeInner::Matrix {
                columns,
                rows,
                scalar,
            } => ra::Type::RtGen(
                ra::RtGen::matrix(columns, rows),
                translate_scalar_no_rust(scalar)?,
            ),
            TypeInner::Scalar(scalar) => match type_translation {
                TypeTranslation::RustScalar => ra::Type::BareScalar(scalar.try_into()?),
                _ => ra::Type::RtGen(ra::RtGen::Scalar, translate_scalar_no_rust(scalar)?),
            },

            TypeInner::Sampler { comparison: false } => ra::Type::Sampler,
            TypeInner::Sampler { comparison: true } => ra::Type::SamplerComparison,
            TypeInner::Image {
                dim,
                arrayed,
                class,
            } => {
                let (scalar_type, multisampled): (ra::Scalar, bool) = match class {
                    naga::ImageClass::Sampled { kind, multi } => (
                        match kind {
                            naga::ScalarKind::Sint => ra::Scalar::I32,
                            naga::ScalarKind::Uint => ra::Scalar::U32,
                            naga::ScalarKind::Float => ra::Scalar::F32,
                            naga::ScalarKind::Bool => ra::Scalar::Bool,
                            naga::ScalarKind::AbstractInt | naga::ScalarKind::AbstractFloat => {
                                unreachable!(
                                    "abstract types should not appear in IR presented to backends"
                                )
                            }
                        },
                        multi,
                    ),
                    naga::ImageClass::Depth { multi } => (ra::Scalar::F32, multi),
                    naga::ImageClass::External => (ra::Scalar::F32, false),
                    naga::ImageClass::Storage { .. } => {
                        return Err(Error::Unimplemented("storage texture types".into()));
                    }
                };
                ra::Type::Texture {
                    dim,
                    multisampled,
                    arrayed,
                    storage_type: Box::new(ra::Type::Ptr(
                        ra::PtrKind::Shared(Some(ra::Label::GLOBALS)),
                        // TODO: we want to support fully statically dispatched texture access,
                        // but that will require more work to either:
                        //
                        // * allow the user to specify a concrete type for the texture storage,
                        // * make the resource struct generic,
                        // * or allow the user to provide their own resource struct (possibly
                        //   corresponding to a single bind group) and adapt to its types.
                        //
                        // `dyn` is a placeholder for further work, and it’s not great to go through
                        // a dynamic dispatch for every texel load.
                        Box::new(ra::Type::DynTextureRead {
                            dim,
                            scalar: scalar_type,
                        }),
                    )),
                }
            }
            TypeInner::Atomic(scalar) => ra::Type::Atomic(scalar.try_into()?),
            TypeInner::Array {
                base,
                size,
                stride: _,
            } => {
                let element_type = Box::new(self.type_ast(module, base, type_translation)?);
                match size {
                    naga::ArraySize::Constant(size) => ra::Type::Array(element_type, size.get()),
                    naga::ArraySize::Pending(_handle) => {
                        return Err(Error::Unimplemented("override array size".into()));
                    }
                    naga::ArraySize::Dynamic => ra::Type::Slice(element_type),
                }
            }
            TypeInner::BindingArray { .. } => {
                return Err(Error::Unimplemented("binding array".into()));
            }
            TypeInner::Pointer {
                base,
                space: pointee_space,
            } => ra::Type::Ptr(
                if self.config.flags.contains(WriterFlags::RAW_POINTERS) {
                    ra::PtrKind::RawMut
                } else {
                    ra::PtrKind::Exclusive(None)
                },
                Box::new(self.type_ast(module, base, TypeTranslation::from(pointee_space))?),
            ),
            TypeInner::ValuePointer {
                size: _,
                scalar: _,
                space: _,
            } => todo!(),
            TypeInner::Struct { .. } => {
                unreachable!("should only see a struct by name");
            }
            TypeInner::AccelerationStructure { .. } => {
                return Err(Error::Unimplemented("type AccelerationStructure".into()));
            }
            TypeInner::RayQuery { .. } => {
                return Err(Error::Unimplemented("type RayQuery".into()));
            }
            TypeInner::HitObject => {
                return Err(Error::Unimplemented("type HitObject".into()));
            }
            TypeInner::CooperativeMatrix { .. } => {
                return Err(Error::Unimplemented("type CooperativeMatrix".into()));
            }
        })
    }

    /// Expression that produces a zero value of the given type.
    ///
    /// Can always fall back to `naga_rust_rt::zero`, but generates a 0 literal if possible
    /// to make the translation easier to process.
    fn zero_value_ast(
        &self,
        module: &Module,
        type_handle: Handle<naga::Type>,
        type_translation: TypeTranslation,
    ) -> ra::Expr {
        fn scalar_zero(scalar: naga::Scalar) -> Option<ra::Expr> {
            let naga::Scalar { kind, width } = scalar;
            Some(match (kind, width) {
                (naga::ScalarKind::Bool, _) => ra::Expr::LitBool(false),
                (naga::ScalarKind::Sint, 4) => ra::Expr::LitI32(0),
                (naga::ScalarKind::Sint, 8) => ra::Expr::LitI64(0),
                (naga::ScalarKind::Uint, 4) => ra::Expr::LitU32(0),
                (naga::ScalarKind::Uint, 8) => ra::Expr::LitU64(0),
                (naga::ScalarKind::Float, 4) => ra::Expr::LitF32(0.0),
                (naga::ScalarKind::Float, 8) => ra::Expr::LitF64(0.0),
                _ => return None,
            })
        }

        match (type_translation, &module.types[type_handle].inner) {
            (TypeTranslation::RustScalar, &TypeInner::Scalar(scalar)) => {
                if let Some(rust_literal) = scalar_zero(scalar) {
                    return rust_literal;
                }
            }
            (TypeTranslation::ShaderScalar | TypeTranslation::Simd, &TypeInner::Scalar(scalar)) => {
                if let Some(rust_literal) = scalar_zero(scalar) {
                    return ra::Expr::call_rt(ra::RtItem::Scalar, [rust_literal]);
                }
            }

            _ => {}
        }

        // Generic fallback for all other cases.
        // TODO: Add a turbofish if WriterFlags::EXPLICIT_TYPES is enabled.
        ra::Expr::call_rt(ra::RtItem::ZeroFn, [])
    }

    /// Returns the expression for the struct whose fields are the translation of
    /// shader global variables.
    pub(crate) fn global_field_access_expr(
        &self,
        module: &Module,
        variable: &naga::GlobalVariable,
    ) -> ra::Expr {
        match (
            GlobalTranslation::get(module, variable).location,
            &self.config.global_struct,
        ) {
            // If we have both resource struct and global struct, the resource struct is
            // nested inside the global struct.
            (GlobalLocation::Resource, Some(_)) => {
                ra::Expr::NamedField(Box::new(ra::Expr::Self_), self.resource_struct_name())
            }
            (GlobalLocation::Resource, None) | (GlobalLocation::Variable, _) => ra::Expr::Self_,
        }
    }

    fn translate_global_variable_to_struct_field(
        &self,
        module: &Module,
        global: &naga::GlobalVariable,
        handle: Handle<naga::GlobalVariable>,
        translation: &GlobalTranslation,
    ) -> Result<ra::Field, Error> {
        let &naga::GlobalVariable {
            name: _, // renamed instead
            space,
            binding: _, // don't (yet) expose numeric binding locations
            ty,
            init: _,
            memory_decorations: _, // TODO: probably need to do things with this
        } = global;

        let mut ty = self.type_ast(module, ty, TypeTranslation::from(space))?;
        if let Some(indirection) = translation.declaration_indirection {
            ty = ra::Type::Ptr(indirection, Box::new(ty));
        }

        let mut attributes = Vec::from_iter(
            self.translate_documentation(module, |dc| dc.global_variables.get(&handle)),
        );

        if let Some(naga::ResourceBinding { group, binding }) = global.binding {
            if !attributes.is_empty() {
                attributes.push(ra::Attribute::Doc(String::new()));
            }
            attributes.push(ra::Attribute::Doc(format!(
                "group({group}) binding({binding})"
            )));
        }

        Ok(ra::Field {
            attributes,
            visibility: self.visibility(),
            name: self.name(&NameKey::GlobalVariable(handle)),
            ty,
        })
    }
    fn global_variable_as_field_initializer_expr(
        &self,
        module: &Module,
        info: &ModuleInfo,
        global: &naga::GlobalVariable,
    ) -> Result<ra::Expr, Error> {
        if let Some(init) = global.init {
            self.translate_expr(
                init,
                &ExpressionCtx::Global {
                    module,
                    module_info: info,
                },
            )
        } else {
            Ok(self.zero_value_ast(module, global.ty, TypeTranslation::Simd))
        }
    }

    /// Translates a [`naga::Constant`] to a Rust `const` item.
    fn translate_global_constant(
        &self,
        module: &Module,
        info: &ModuleInfo,
        handle: Handle<naga::Constant>,
    ) -> Result<ra::ConstItem, Error> {
        let name = self.name(&NameKey::Constant(handle));
        let visibility = self.visibility();
        let ty = self.type_ast(
            module,
            module.constants[handle].ty,
            TypeTranslation::ShaderScalar,
        )?;
        let init = module.constants[handle].init;

        Ok(ra::ConstItem {
            attributes: Vec::from_iter(
                self.translate_documentation(module, |dc| dc.constants.get(&handle))
                    .chain([ra::Attribute::AllowNonUpperCaseGlobals]),
            ),
            visibility,
            name,
            ty,
            value: self.translate_expr(
                init,
                &ExpressionCtx::Global {
                    module,
                    module_info: info,
                },
            )?,
        })
    }

    /// Translates a [`naga::Override`] to a Rust `const` item.
    fn translate_override(
        &self,
        module: &Module,
        info: &ModuleInfo,
        handle: Handle<naga::Override>,
    ) -> Result<ra::ConstItem, Error> {
        let name = self.name(&NameKey::Override(handle));
        let visibility = self.visibility();
        let ty = self.type_ast(
            module,
            module.overrides[handle].ty,
            TypeTranslation::ShaderScalar,
        )?;
        let value = match module.overrides[handle].init {
            Some(initializer) => self.translate_expr(
                initializer,
                &ExpressionCtx::Global {
                    module,
                    module_info: info,
                },
            )?,
            None => self.unimplemented_expr("override declarations without initializers")?,
        };

        Ok(ra::ConstItem {
            attributes: vec![], // Naga does not provide doc-strings for overrides.
            visibility,
            name,
            ty,
            value,
        })
    }

    /// Translate a printf-style format string, in the format Naga’s validator accepts
    /// (<https://docs.rs/naga/31.0.1/src/naga/valid/function.rs.html#1875>).
    ///
    /// Returns the Rust-style format string and the number of arguments expected
    /// (which should be caught by Naga if it’s wrong, but we might as well check our own work).
    ///
    /// # Errors
    ///
    /// Returns an error if the format string contains an element we do not recognize.
    ///
    /// # Panics
    ///
    /// Panics if the format string is erroneous in a way that should not have passed
    /// Naga’s validator.
    #[allow(clippy::manual_range_patterns)]
    fn translate_format_string(
        &self,
        printf_format_string: &str,
    ) -> Result<(ra::FormatString, usize), Error> {
        let mut rust_format_string = String::with_capacity(printf_format_string.len());
        let mut parameter_count = 0;
        let mut iter = printf_format_string.chars().peekable();

        while let Some(c) = iter.next() {
            match c {
                // Parse printf-style formatting.
                '%' => {
                    if iter.next_if_eq(&'%').is_some() {
                        rust_format_string.push('%');
                        continue;
                    } else {
                        // The character *must* be part of a specifier, so we can start handling
                        // that.
                    }

                    rust_format_string.push_str("{:");
                    parameter_count += 1;

                    // Parse width field.
                    while let Some(c) = iter.next_if(char::is_ascii_digit) {
                        // same interpretation in Rust
                        rust_format_string.push(c);
                    }

                    // Parse precision field, passed through.
                    // TODO: Rust and C do not perfectly agree on how precision is interpreted.
                    // Translate the details.
                    if iter.next_if_eq(&'.').is_some() {
                        rust_format_string.push('.');
                        while let Some(c) = iter.next_if(char::is_ascii_digit) {
                            rust_format_string.push(c);
                        }
                    }

                    // Parse vector indication (ignored for now)
                    // Note: Naga validator does not accept this, but it is listed in
                    // <https://vulkan.lunarg.com/doc/view/latest/windows/debug_printf.html>
                    // so I assume we should be prepared for it.
                    if iter.next_if_eq(&'v').is_some() {
                        match iter
                            .next()
                            .unwrap_or_else(|| unreachable!("truncated format string"))
                        {
                            '2' | '3' | '4' => {}
                            c => {
                                return Err(Error::Unimplemented(format!(
                                    "printf vector length 'v{}'",
                                    c.escape_debug()
                                )));
                            }
                        }

                        // Reject vectors because we have not implemented formatting for them
                        // and so the resulting code would not compile.
                        return Err(Error::Unimplemented(String::from("printf with vectors")));
                    }

                    if iter.next_if_eq(&'l').is_some() {
                        // ignore "long" length modifier
                    }

                    match iter
                        .next()
                        .unwrap_or_else(|| unreachable!("truncated format string"))
                    {
                        '%' => unreachable!("% was processed earlier"),

                        'd' | 'i' | 'u' | 'f' | 'F' | 'g' | 'G' => rust_format_string.push('}'),
                        'e' => rust_format_string.push_str("e}"),
                        'E' => rust_format_string.push_str("E}"),
                        'o' => rust_format_string.push_str("o}"),
                        // Note: Naga validator does not accept 'a' | 'A',
                        // but it is listed in <https://en.cppreference.com/c/io/fprintf> and
                        // <https://vulkan.lunarg.com/doc/view/latest/windows/debug_printf.html>.
                        'x' | 'a' => rust_format_string.push_str("x}"),
                        'X' | 'A' => rust_format_string.push_str("X}"),
                        // Note: Naga validator does not accept 'p',
                        // but it is listed in <https://en.cppreference.com/c/io/fprintf> and
                        // <https://vulkan.lunarg.com/doc/view/latest/windows/debug_printf.html>.
                        'p' => rust_format_string.push_str("p}"),

                        c => {
                            return Err(Error::Unimplemented(format!(
                                "printf specifier '{}'",
                                c.escape_debug()
                            )));
                        }
                    }
                }

                // Escape Rust format string characters.
                '{' => rust_format_string.push_str("{{"),
                '}' => rust_format_string.push_str("}}"),

                // Pass through characters that are not special to printf or Rust.
                _ => rust_format_string.push(c),
            }
        }

        Ok((ra::FormatString(rust_format_string), parameter_count))
    }

    /// For a feature that naga-rust does not support, either return an immediate conversion error,
    /// or an expression that panics when executed, depending on configuration.
    ///
    /// TODO: The message could be made better by naming the enclosing function.
    fn unimplemented_expr(&self, unimplemented_feature: &'static str) -> Result<ra::Expr, Error> {
        assert!(
            !unimplemented_feature.contains(['{', '}']),
            "escaping format strings not supported yet"
        );

        if self.config.flags.contains(WriterFlags::ALLOW_UNIMPLEMENTED) {
            Ok(ra::Expr::FormatLikeMacro {
                // Note: We cannot use `unimplemented!()` because it is not yet callable in const
                // context, but that doesn’t particularly matter because the difference is mainly
                // for code being self-explanatory, and this is generated code.
                macro_path: ra::FormatMacro::Panic,
                format_string: ra::FormatString(alloc::format!(
                    "this shader function uses a feature which \
                    cannot yet be translated to Rust, {unimplemented_feature}"
                )),
                arguments: Vec::new(),
            })
        } else {
            Err(Error::Unimplemented(unimplemented_feature.into()))
        }
    }

    fn unimplemented_stmt(
        &self,
        unimplemented_feature: &'static str,
    ) -> Result<ra::Statement, Error> {
        Ok(ra::Statement::Expr(
            self.unimplemented_expr(unimplemented_feature)?,
        ))
    }

    fn visibility(&self) -> ra::Visibility {
        if self.config.flags.contains(WriterFlags::PUBLIC) {
            ra::Visibility::Public
        } else {
            ra::Visibility::Private
        }
    }

    fn name(&self, key: &NameKey) -> ra::Ident {
        ra::ident(&self.names[key])
    }

    /// Get the name of the resource struct field in the global struct.
    ///
    /// Panics if called without both structs being configured.
    fn resource_struct_name(&self) -> ra::Ident {
        self.resources_field_name
            .as_ref()
            .expect("resource struct is needed but was not given a field name")
            .clone()
    }

    /// Extract the doc comments for a module element, with leading "/// " stripped because Naga doesn’t,
    /// and convert to Rust doc attributes.
    ///
    /// Returns nothing if the configuration is set to disable doc comments.
    fn translate_documentation(
        &self,
        module: &Module,
        getter: impl FnOnce(&naga::DocComments) -> Option<&Vec<String>>,
    ) -> impl Iterator<Item = ra::Attribute> {
        let doc_comments: Option<&naga::DocComments> = if self
            .config
            .flags
            .contains(WriterFlags::INCLUDE_DOCUMENTATION)
        {
            module.doc_comments.as_deref()
        } else {
            None
        };
        doc_comments
            .and_then(getter)
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(|original_string| {
                /// Priority ordered list of prefixes to try removing.
                /// No more than one prefix is removed.
                const PREFIXES_TO_STRIP: &[&str] = &["/// ", "//! ", "///", "//!"];

                let trimmed_string = PREFIXES_TO_STRIP
                    .iter()
                    .find_map(|prefix| original_string.strip_prefix(prefix))
                    .unwrap_or(original_string);

                ra::Attribute::Doc(trimmed_string.to_string())
            })
    }
}

// -------------------------------------------------------------------------------------------------

/// Context passed down when translating an expression, which might be either inside a
/// function, or an initializer expression not inside of a function.
enum ExpressionCtx<'a> {
    Global {
        module: &'a Module,
        module_info: &'a ModuleInfo,
    },
    Function {
        module: &'a Module,
        //module_info: &'a ModuleInfo,
        func_ctx: &'a back::FunctionCtx<'a>,
    },
}

impl<'a> ExpressionCtx<'a> {
    #[track_caller]
    fn expect_func_ctx(&self) -> &'a back::FunctionCtx<'a> {
        match self {
            ExpressionCtx::Function { func_ctx, .. } => func_ctx,
            ExpressionCtx::Global { .. } => {
                unreachable!("attempting to access the function context outside of a function")
            }
        }
    }

    fn module(&self) -> &'a Module {
        match self {
            ExpressionCtx::Global { module, .. } => module,
            ExpressionCtx::Function { module, .. } => module,
        }
    }

    fn expressions(&self) -> &'a naga::Arena<Expression> {
        match self {
            ExpressionCtx::Global { module, .. } => &module.global_expressions,
            ExpressionCtx::Function { func_ctx, .. } => func_ctx.expressions,
        }
    }

    fn types(&self) -> &'a naga::UniqueArena<naga::Type> {
        &self.module().types
    }

    fn resolve_type(&self, handle: Handle<Expression>) -> &'a TypeInner {
        match self {
            ExpressionCtx::Global { module_info, .. } => &module_info[handle],
            ExpressionCtx::Function { func_ctx, .. } => &func_ctx.info[handle].ty,
        }
        .inner_with(self.types())
    }
}

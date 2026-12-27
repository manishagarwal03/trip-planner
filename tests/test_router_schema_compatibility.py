"""Provider schema is shallow/unbounded; local Pydantic validation stays strict."""
import json
import unittest

from pydantic import ValidationError
from trip_planner.models.conversation import Capability, ContextField, ContextUpdate, RouterDecision


class RouterSchemaCompatibilityTests(unittest.TestCase):
    def test_validation_and_serialization_schemas_exclude_grammar_constraints(self):
        for mode in ("validation", "serialization"):
            with self.subTest(mode=mode):
                schema = RouterDecision.model_json_schema(mode=mode)
                def visit(node):
                    if isinstance(node, dict):
                        for key, value in node.items():
                            self.assertNotIn(key, {
                                "enum", "minItems", "maxItems", "minLength", "maxLength",
                                "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
                                "pattern", "format",
                            })
                            visit(value)
                    elif isinstance(node, list):
                        for value in node:
                            visit(value)
                visit(schema)
                self.assertEqual(schema["properties"]["actions"]["items"]["type"], "string")
                self.assertEqual(schema["$defs"]["ContextUpdate"]["properties"]["field"]["type"], "string")

    def test_valid_output_preserves_enum_types(self):
        value = RouterDecision.model_validate_json(json.dumps({
            "actions": ["transport"], "updates": [
                {"field": "origin", "values": ["Dubai"], "quote": "from Dubai"}
            ]}))
        self.assertIs(value.actions[0], Capability.TRANSPORT)
        self.assertIs(value.updates[0].field, ContextField.ORIGIN)
        self.assertEqual(RouterDecision.model_validate_json(value.model_dump_json()), value)

    def test_unknown_action_and_field_rejected_locally(self):
        with self.assertRaises(ValidationError):
            RouterDecision(actions=["execute_arbitrary_action"])
        with self.assertRaises(ValidationError):
            ContextUpdate(field="unknown_field", quote="some value")

    def test_bounds_still_enforced_locally(self):
        with self.assertRaises(ValidationError):
            ContextUpdate(field="origin", quote="")
        with self.assertRaises(ValidationError):
            ContextUpdate(field="origin", quote="x"*501)
        with self.assertRaises(ValidationError):
            ContextUpdate(field="preferred_activities", quote="activities", values=["x"]*21)
        with self.assertRaises(ValidationError):
            RouterDecision(actions=["hotel"]*7)
        with self.assertRaises(ValidationError):
            RouterDecision(updates=[ContextUpdate(field="origin", quote="Dubai")]*25)
        for count in (0, 6):
            with self.assertRaises(ValidationError):
                RouterDecision(candidate_limit=count)


if __name__ == "__main__":
    unittest.main()
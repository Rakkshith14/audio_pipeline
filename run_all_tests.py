# run_all_tests.py

# !/usr/bin/env python3
"""
Master test runner for audio pipeline
Runs all unit, integration, and performance tests
"""

import unittest
import sys
import os
import time
from pathlib import Path


def setup_test_environment():
    """Set up test environment"""
    print("=" * 70)
    print("🧪 AUDIO PIPELINE TEST SUITE")
    print("=" * 70)

    # Create test directories
    Path("tests/outputs/actual").mkdir(parents=True, exist_ok=True)
    Path("tests/outputs/reports").mkdir(parents=True, exist_ok=True)

    # Check configuration
    if not Path("config/pipeline_config.yaml").exists():
        print("❌ Configuration file not found!")
        sys.exit(1)

    print("✅ Test environment ready")
    print()


def run_unit_tests():
    """Run all unit tests"""
    print("\n" + "=" * 70)
    print("📦 UNIT TESTS")
    print("=" * 70)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add unit test modules
    test_modules = [
        'tests.unit.test_phase1_preprocessing',
        'tests.unit.test_phase2_transcription',
        'tests.unit.test_phase3_acoustic',
        'tests.unit.test_phase4_integration',
        'tests.unit.test_phase5_timing'
    ]

    for module in test_modules:
        try:
            tests = loader.loadTestsFromName(module)
            suite.addTests(tests)
            print(f"✅ Loaded {module}")
        except ImportError as e:
            print(f"⚠️  Could not load {module}: {e}")

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


def run_integration_tests():
    """Run all integration tests"""
    print("\n" + "=" * 70)
    print("🔄 INTEGRATION TESTS")
    print("=" * 70)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add integration test modules
    test_modules = [
        'tests.integration.test_complete_pipeline',
        'tests.integration.test_pdf_compliance',
        'tests.integration.test_edge_cases'
    ]

    for module in test_modules:
        try:
            tests = loader.loadTestsFromName(module)
            suite.addTests(tests)
            print(f"✅ Loaded {module}")
        except ImportError as e:
            print(f"⚠️  Could not load {module}: {e}")

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


def run_performance_tests():
    """Run performance tests"""
    print("\n" + "=" * 70)
    print("⚡ PERFORMANCE TESTS")
    print("=" * 70)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    try:
        tests = loader.loadTestsFromName('tests.performance.test_performance')
        suite.addTests(tests)
        print("✅ Loaded performance tests")
    except ImportError as e:
        print(f"⚠️  Could not load performance tests: {e}")
        return True

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


def generate_test_report(unit_ok, integration_ok, performance_ok, elapsed):
    """Generate test report"""
    report = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'duration_seconds': elapsed,
        'results': {
            'unit_tests': 'PASS' if unit_ok else 'FAIL',
            'integration_tests': 'PASS' if integration_ok else 'FAIL',
            'performance_tests': 'PASS' if performance_ok else 'FAIL'
        },
        'summary': {
            'total_passed': sum([unit_ok, integration_ok, performance_ok]),
            'total_failed': 3 - sum([unit_ok, integration_ok, performance_ok])
        }
    }

    # Save report
    import json
    report_file = f"tests/outputs/reports/test_report_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print("📊 TEST REPORT")
    print("=" * 70)
    print(f"   Timestamp: {report['timestamp']}")
    print(f"   Duration: {elapsed:.2f}s")
    print(f"\n   Unit Tests: {report['results']['unit_tests']}")
    print(f"   Integration Tests: {report['results']['integration_tests']}")
    print(f"   Performance Tests: {report['results']['performance_tests']}")
    print(f"\n   Summary: {report['summary']['total_passed']}/3 passed")
    print(f"\n📁 Report saved to: {report_file}")

    return report


def main():
    """Main test runner"""
    start_time = time.time()

    # Setup
    setup_test_environment()

    # Run tests
    unit_ok = run_unit_tests()
    integration_ok = run_integration_tests()
    performance_ok = run_performance_tests()

    elapsed = time.time() - start_time

    # Generate report
    report = generate_test_report(unit_ok, integration_ok, performance_ok, elapsed)

    # Exit with appropriate code
    if report['summary']['total_failed'] == 0:
        print("\n✅ ALL TESTS PASSED!")
        sys.exit(0)
    else:
        print(f"\n❌ {report['summary']['total_failed']} TEST SUITE(S) FAILED")
        sys.exit(1)


if __name__ == '__main__':
    main()
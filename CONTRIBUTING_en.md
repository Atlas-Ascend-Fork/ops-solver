# Contribution Guide

## Learn About the Code of Conduct

This project welcomes all developers to try it out and contribute. Before participating in community contributions, see [cann-community](https://gitcode.com/cann/community) to learn about the code of conduct, sign the CLA agreement, and learn about the contribution process of the source code repository.

## Sign the CLA

Before participating in project contributions, you need to sign the CANN open-source project Contributor License Agreement (CLA).

Based on your participation role, choose to sign the corporate CLA, corporate contributor CLA, individual CLA, or enterprise administrator CLA. Click [here](https://clasign.osinfra.cn/sign/68cbd4a3dbabc050b436cdd4) to sign.

- Corporate CLA: participate as an enterprise and sign the CLA on behalf of the enterprise. The CLA is usually signed by enterprise administrators.
- Corporate contributor CLA: if you are an employee of an enterprise that has signed the corporate CLA, apply to sign the corporate contributor CLA. Select your enterprise on the application page. After you apply, an enterprise administrator approves the application. You can start contributing after the approval is complete.
- Individual CLA: participate as an individual who is not an enterprise employee. Sign the individual CLA.
- Enterprise administrator: participate as an enterprise administrator. Sign the enterprise administrator CLA. Enterprise administrators have the right to approve applications for the corporate contributor CLA and manage personnel.

## Contribute

After signing the CLA, you can start your contribution journey. There are many ways to contribute, and every contribution is welcomed and valued.

All issues you find or new ideas you want to contribute can be reported, discussed, and tracked through [Issues](#submit-issue). Later, the associated issue is closed after the [code contribution](#contribute-code) Pull-Request is merged.

> 📝 **Note**
>
> - If you encounter problems when submitting a PR, ask questions in [Issues](https://gitcode.com/cann/ops-solver/issues).

### Contribution Types

- Operator bug fixes

  If you find operator bugs in this repository and want to fix them, create an issue in the repository for feedback and tracking.

  Follow the instructions in [Submit/Process Issues](#submit-issue) below to create a `Bug-Report` issue to describe the bug,
  and then enter "/assign" or "/assign @yourself" in the comment box to assign the issue to yourself.

- Operator optimization

  If you have ideas on generalization enhancement or performance optimization for the implementation of some operators in this repository, and want to implement these optimization points, you are welcome to contribute operator optimizations.

  Follow the instructions in [Submit/Process Issues](#submit-issue) below to create a `Requirement` issue to describe the optimization points, and provide your design solution,
  and then enter "/assign" or "/assign @yourself" in the comment box to assign the issue to yourself for tracking the optimization.

- New operator contributions

  If you have brand-new operators to design and implement based on Ascend chips, you are welcome to propose new ideas and designs in issues and discuss them with the Ascend team.

  Follow the instructions in [Submit/Process Issues](#submit-issue) below to create a `Requirement` issue to provide the description and design solution of your new operator.
  The Ascend team will communicate with you to confirm, and provide a proper `contrib` directory category for your operator. You can then contribute your new operator to the corresponding category directory.

  In addition, you need to comment "/assign" or "/assign @yourself" in the submitted issue to claim it, and submit the new operator to the code repository later.

- Documentation correction

  If you find description errors in some operator documents in the repository, create an issue in the repository for feedback and fix them.

  Follow the instructions in [Submit/Process Issues](#submit-issue) below to create a `Documentation` issue to point out the problems in the corresponding document,
  and then enter "/assign" or "/assign @yourself" in the comment box to assign the issue to yourself for correcting the document description.

- Help resolve issues of others

  If you have a proper solution to a problem encountered by others in the community, post comments in the issue to communicate, help others resolve problems and pain points, and improve usability together.

  If the corresponding issue requires code modification, enter "/assign" or "/assign @yourself" in the issue comment box to assign the issue to yourself, and track and help resolve the problem.

### <a name="submit-issue"></a>Submit/Process Issues

- Find the issue list:

  On the GitCode homepage of the [ops-solver](https://gitcode.com/cann/ops-solver) project, click "Issues" to find the issue list.

- Submit an issue

  If you are going to report a bug or submit a requirement to the community, or contribute your opinions or suggestions to the community, submit an [Issue](https://gitcode.com/cann/ops-solver/issues).

- Participate in issue discussions

  Each issue supports discussion among developers. If you are interested, express your opinions in the comment area.

- Find an issue you want to handle

  If you want to handle one of the issues, assign it to yourself. Just enter "/assign" or "/assign @yourself" in the comment box, and the bot assigns the issue to you. Your name appears in the owner list.

### <a name="contribute-code"></a>Contribute Code

1. Prepare the CANN development environment

   If you want to participate in coding contributions, prepare the CANN development environment. For details, see [Environment Preparation](./docs/en/install/quick_install.md).

2. Learn about development notes for ops-solver

   1) See [Tool Version Requirements and Installation](./docs/en/install/quick_install.md#install-basic-dependencies) to learn about the environment and tool requirements for coding contributions.

   2) The software code of ops-solver complies with the license agreement: CANN Open Software License Agreement Version 2.0. For details about the agreement, see the [LICENSE](./LICENSE) file. If you contribute code to the ops-solver source code repository, comply with this agreement.

     Add the following statement to the header of newly created source code files such as cpp, cc, and h:

     ```txt
     /**
      * Copyright (c) 2026 [Name of the copyright owner].
      * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
      * CANN Open Software License Agreement Version 2.0 (the "License").
      * Please refer to the License for details. You may not use this file except in compliance with the License.
      * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
      * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
      * See LICENSE in the root of the software repository for the full text of the License.
      */
     ```

     Add the following statement to the header of newly created files such as py and sh:

     ```txt
     # Copyright (c) 2026 [Name of the copyright owner].
     # This program is free software, you can redistribute it and/or modify it under the terms and conditions of
     # CANN Open Software License Agreement Version 2.0 (the "License").
     # Please refer to the License for details. You may not use this file except in compliance with the License.
     # THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
     # INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
     # See LICENSE in the root of the software repository for the full text of the License.
     # ================================================================================================================
     ```

    - If you contribute only as an individual and you own the copyright of the contributed content, replace `[Name of the copyright owner]` in the first line with your name.
    - If you contribute on behalf of your employer, or your employer owns the copyright of the contributed content, replace `[Name of the copyright owner]` in the first line with the name of your employer.

      If you have any questions about the copyright ownership of the contributed content, consult your legal advisor or the legal team of your employer.

    - `2026` in the first line is the year when you create or modify the file. Modify it based on the actual time.

3. Local quality gate before submission (pre-commit)

   The repository hooks a local quality gate through pre-commit (see [.pre-commit-config.yaml](./.pre-commit-config.yaml)), covering code format (clang-format, ruff), spelling (typos), basic file checks, and open-source compliance (OAT). Host test regressions run in full under the HostUT gate of the PR pipeline, and operator function and accuracy regressions run incrementally under the PreSmoke gate; they are no longer hooked into pre-commit (for coverage and how to run the tests, see [test/README.md](./tests/README_en.md) and [docs/en/ci_tests.md](./docs/en/ci_tests.md)). You are advised to run the following commands in the repository root directory before submitting a Pull-Request:

   ```bash
   python3 -m pip install -r requirements.txt
   python3 -m pip install pre-commit
   pre-commit run --all-files
   ```

   The local gate items are the same as those of the remote pipeline check. Passing the gate locally avoids exposing format or regression problems only after the PR triggers compilation.

4. Code download and contribution process

   (1) Before code development, fork the ops-solver repository to your personal repository, download the personal repository to the local host, and modify the code on a local branch.
   (2) After the code is verified to meet contribution requirements, submit a Pull-Request to contribute the code to ops-solver. You can find the submitted Pull-Request in the [Pull-Request list](https://gitcode.com/cann/ops-solver/pulls).
   (3) In the comment area of the submitted Pull-Request, comment `compile` to trigger compilation.
   (4) Check the gate test results. If the tests fail, modify the code locally based on the problem prompts. If the tests pass, the PR is assigned to a committer for review. Pay attention to the review comments of the committer.
   (5) After your PR passes the review, the code is merged into the ops-solver source code repository.
